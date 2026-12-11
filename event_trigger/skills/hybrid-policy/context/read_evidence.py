"""Read JSON fields, batch-selected ACKs, or a raw history index; no motion."""
import argparse
import json
import hashlib
from pathlib import Path

MAX_STRIP_PIXELS = 8_000_000


def pointer(value, path):
    for key in path.lstrip('#').split('/')[1:]:
        key = key.replace('~1', '/').replace('~0', '~')
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def transitions(value, start=None, end=None, *, arm=None, fields=None, camera=None,
                ranges=None, steps=None, stride=None):
    rows = value['transitions'] if isinstance(value, dict) else value
    intervals = ranges or ([] if start is None else [(start, end)])
    selected_steps = set(steps or [])
    if stride is not None and (type(stride) is not int or stride < 1):
        raise ValueError('Stride must be a positive integer')
    # Keep every requested ACK unless the actor explicitly chooses a stride.
    # Exact --steps always survive. Each range keeps both available endpoints.
    for lo, hi in intervals:
        available = sorted({row['after_step_id'] for row in rows
                            if row.get('after_step_id') is not None
                            and lo <= row['after_step_id'] <= hi})
        if not available:
            continue
        first, last = available[0], available[-1]
        if stride is None or stride == 1:
            selected_steps.update(available)
            continue
        targets = [*range(first, last+1, stride), last]
        selected_steps.update(min(available, key=lambda ack: (abs(ack-target), ack))
                              for target in targets)
    requested_fields = fields
    fields = fields or ['before_step_id', 'after_step_id', 'source', 'executed_action',
                        'before_eef', 'after_eef', 'before_images', 'after_images']
    available = {key for row in rows for key in row}
    unknown = set(fields) - available
    if unknown and rows and requested_fields:
        raise ValueError('Unknown history fields: ' + ', '.join(sorted(unknown)) +
                         '. Available: ' + ', '.join(sorted(available)))
    result = []
    for row in rows:
        ack = row.get('after_step_id')
        if ack is None or ack not in selected_steps:
            continue
        selected = {key: row[key] for key in fields if key in row}
        for key in ('before_eef', 'after_eef'):
            if arm and key in selected:
                selected[key] = {arm: selected[key][arm]}
        for key in ('executed_action', 'before_state', 'after_state'):
            if arm and key in selected:
                offset = 0 if arm == 'left' else 7
                selected[key] = selected[key][offset:offset+7]
        for key in ('before_images', 'after_images'):
            if camera and key in selected:
                selected[key] = [image for image in selected[key] if image['camera'] == camera]
        result.append(selected)
    return result


def history_index(value, *, arm=None):
    """Navigation from actual commands only; command edges are not grasp proof."""
    rows = value['transitions'] if isinstance(value, dict) else value
    segments, edges = [], []
    previous, previous_ack = None, None
    arms = (arm,) if arm else ('left', 'right')
    for row in rows:
        ack = row.get('after_step_id')
        if ack is None:
            continue
        source = row.get('source')
        if not segments or segments[-1]['source'] != source or segments[-1]['end_ack'] != ack - 1:
            segments.append(dict(source=source, start_ack=ack, end_ack=ack))
        else:
            segments[-1]['end_ack'] = ack
        action = row.get('executed_action')
        before = previous if previous_ack == ack - 1 and previous is not None else row.get('before_state')
        if action is not None and before is not None:
            for side in arms:
                j = 6 if side == 'left' else 13
                if (before[j] >= .5) != (action[j] >= .5):
                    edges.append(dict(after_step_id=ack, arm=side,
                                      opening_before=before[j], opening_after=action[j]))
        previous, previous_ack = action, ack
    return dict(record_count=len(rows),
                ack_range=[segments[0]['start_ack'], segments[-1]['end_ack']] if segments else None,
                source_intervals=segments, opening_crossings=edges,
                opening_threshold=.5, meaning='Actual command index; no object-state or success labels')


def image_strip(rows, output, *, camera, arm=None, crop=None, scale=1):
    """One pixel-bounded representation of the actor's selected actual frames."""
    from PIL import Image, ImageDraw
    if not camera or not rows:
        raise ValueError('A strip requires --camera and selected actual ACKs')
    frames = []
    frames_index = []
    for row in rows:
        paths = [im['path'] for im in row['after_images'] if im['camera'] == camera]
        if len(paths) != 1:
            raise ValueError('Each selected ACK must have exactly one requested camera')
        with Image.open(paths[0]) as source:
            frame = source.convert('RGB')
            if crop is not None:
                x0, y0, x1, y1 = crop
                if not (0 <= x0 < x1 <= frame.width and 0 <= y0 < y1 <= frame.height):
                    raise ValueError('Crop must lie inside each actual camera image')
                frame = frame.crop(crop)
            if type(scale) is not int or not 1 <= scale <= 4:
                raise ValueError('Scale must be an integer from 1 to 4')
            if scale != 1:
                frame = frame.resize((frame.width * scale, frame.height * scale),
                                     resample=Image.Resampling.NEAREST)
            if frame.width * (frame.height + 20) * (len(frames) + 1) > MAX_STRIP_PIXELS:
                raise ValueError('Selected RGB exceeds tool capacity of '
                                 f'{MAX_STRIP_PIXELS} pixels; choose ACKs, camera, crop or scale. '
                                 'No frames were sampled or discarded.')
            frames.append(frame)
        frames_index.append(dict(ack=row['after_step_id']))
    width, height = frames[0].size
    if any(frame.size != (width, height) for frame in frames):
        raise ValueError('Camera dimensions changed across the selected interval')
    # Keep small fixed-camera comparisons on one common vertical baseline.
    # Wrist camera motion is not a stationary reference.
    columns = min(len(frames), max(1, 1536 // width))
    canvas_size = (width * columns, (height + 20) * ((len(frames) + columns - 1) // columns))
    if canvas_size[0] * canvas_size[1] > MAX_STRIP_PIXELS:
        raise ValueError('Selected RGB layout exceeds tool capacity of '
                         f'{MAX_STRIP_PIXELS} pixels; choose ACKs, camera, crop or scale. '
                         'No frames were sampled or discarded.')
    strip = Image.new('RGB', canvas_size, 'white')
    draw = ImageDraw.Draw(strip)
    for i, frame in enumerate(frames):
        x, y = (i % columns) * width, (i // columns) * (height + 20)
        draw.text((x + 4, y + 3), f'ACK {rows[i]["after_step_id"]}', fill='black')
        strip.paste(frame, (x, y + 20))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    strip.save(output)
    # Read-only delivery bookkeeping: the host commits this only after the
    # image-view receipt. Preparing a strip alone never marks its frames seen.
    sources = [im for row in rows for im in row['after_images'] if im['camera'] == camera]
    output.with_suffix(output.suffix + '.sources.json').write_text(json.dumps(dict(
        image_sha256=hashlib.sha256(output.read_bytes()).hexdigest(), source_images=sources,
        crop=crop, scale=scale, camera=camera)))
    return dict(image_path=str(output.resolve()), camera=camera, actual_frames=frames_index,
                crop=crop, scale=scale,
                representation='Actual RGB in chronological order; inspect this representation once, not individual copies.')


def validate_selection(args, parser):
    if args.stride is not None and args.stride < 1:
        parser.error('--stride must be positive')
    if args.strip and (args.index or args.pointer is not None):
        parser.error('--strip requires --acks or --steps')
    if any(lo < 0 or hi < lo for lo, hi in (args.acks or [])) or any(i < 0 for i in (args.steps or [])):
        parser.error('ACK selections must be nonnegative and ranges ordered')


def read_selection(value, args, parser):
    validate_selection(args, parser)
    if args.pointer is not None:
        return pointer(value, args.pointer)
    if args.index:
        return history_index(value, arm=args.arm)
    result = transitions(value, ranges=args.acks, steps=args.steps,
                         arm=args.arm, stride=args.stride,
                         fields=['after_step_id', 'after_images'] if args.strip else args.fields,
                         camera=args.camera)
    if not args.strip:
        return result
    latest = args.path.parent.parent / 'latest.json'
    # Preparation does not commit delivery. The host records image receipts
    # only after the actor actually views the resulting representation.
    observation = json.loads(latest.read_text()) if latest.is_file() else {}
    current = observation.get('step_id')
    cache_path = Path.cwd() / 'context/image_receipts.json'
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    window_path = cache_path.with_name('api_context_window.json')
    if window_path.is_file():
        window = json.loads(window_path.read_text())
        if window.get('generation') != cache.get('generation'):
            cache = window
    seen = ({tuple(item) for item in cache.get('images', [])}
            if observation.get('episode_id') and cache.get('episode_id') == observation['episode_id']
            else set())
    retained, omitted = [], []
    for row in result:
        image = next((im for im in row['after_images'] if im['camera'] == args.camera), None)
        duplicate = (image is not None and not args.crop and
            (args.camera, hashlib.sha256(Path(image['path']).read_bytes()).hexdigest()) in seen)
        if row['after_step_id'] == current or duplicate:
            omitted.append(row['after_step_id'])
        else:
            retained.append(row)
    result = (image_strip(retained, args.strip, camera=args.camera, arm=args.arm,
                          crop=args.crop, scale=args.scale) if retained else
              dict(already_delivered_step=current, image_path=None,
                   instruction='Reuse the camera images already delivered in this review/context; no new image was created.'))
    if omitted:
        result['reuse_delivered_acks'] = omitted
    return result


def batch_selections(value, path, requests, parser):
    """One manifest read; existing selection and image-delivery rules per query."""
    if not isinstance(requests, list) or not requests:
        parser.error('--batch requires a nonempty JSON array of selections')
    allowed = {'pointer', 'index', 'acks', 'steps', 'arm', 'fields', 'camera',
               'stride', 'strip', 'crop', 'scale'}
    prepared, outputs, seen, destinations = [], [], {}, {}
    for request in requests:
        if not isinstance(request, dict) or set(request) - allowed:
            parser.error('Batch entries accept only reader selection options')
        argv = [str(path)]
        for key, item in request.items():
            if key == 'acks':
                if not isinstance(item, list) or not item or any(
                        not isinstance(pair, list) or len(pair) != 2 for pair in item):
                    parser.error('Batch acks must be a nonempty array of [start, end] pairs')
                for pair in item:
                    argv.extend(['--acks', *map(str, pair)])
            elif key == 'index':
                if item is not True:
                    parser.error('Batch index must be true')
                argv.append('--index')
            elif key in ('steps', 'fields', 'crop'):
                if not isinstance(item, list) or not item:
                    parser.error('Batch ' + key + ' must be a nonempty array')
                argv.extend(['--' + key, *map(str, item)])
            else:
                argv.extend(['--' + key, str(item)])
        args = parser.parse_args(argv)
        validate_selection(args, parser)
        identity = dict(vars(args), path=str(path), strip=bool(args.strip))
        identity.pop('batch')
        key = json.dumps(identity, sort_keys=True)
        destination = args.strip.resolve() if args.strip else None
        if destination in destinations and destinations[destination] != key:
            parser.error('Distinct batch strips require distinct output paths')
        if destination is not None:
            destinations[destination] = key
        prepared.append((key, args))
    # Validate selection arguments before preparing output. Repeated identical
    # requests share one representation, without marking it delivered on disk.
    for key, args in prepared:
        if key in seen:
            outputs.append(dict(reuse_batch_result=seen[key]))
        else:
            seen[key] = len(outputs)
            outputs.append(read_selection(value, args, parser))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--pointer')
    group.add_argument('--acks', nargs=2, type=int, action='append', metavar=('START', 'END'),
                       help='One or more inclusive ranges in a single read')
    group.add_argument('--steps', nargs='+', type=int, help='Exact ACKs in one chronological read')
    group.add_argument('--index', action='store_true', help='Compact source intervals and actual opening crossings')
    group.add_argument('--batch', help='JSON array of selection options; read all needed fields/cameras in one command')
    parser.add_argument('--arm', choices=('left', 'right'))
    parser.add_argument('--fields', nargs='+')
    parser.add_argument('--camera', choices=('cam_high', 'cam_left_wrist', 'cam_right_wrist'))
    parser.add_argument('--stride', type=int,
                        help='Optional physical ACK interval; ranges retain every actual ACK by default')
    parser.add_argument('--strip', type=Path, help='Write selected frames from --camera as one pixel-bounded image; print its path and ACKs')
    parser.add_argument('--crop', nargs=4, type=int, metavar=('X0', 'Y0', 'X1', 'Y1'),
                        help='Optional single camera crop, applied before the first strip view')
    parser.add_argument('--scale', type=int, default=1, choices=range(1, 5))
    args = parser.parse_args()
    value = json.loads(args.path.read_text())
    if args.batch is not None:
        try:
            requests = json.loads(args.batch)
        except ValueError:
            parser.error('--batch must be valid JSON')
        if any(getattr(args, key) is not None for key in ('arm', 'fields', 'camera', 'stride', 'strip', 'crop')) or args.scale != 1:
            parser.error('Put batch selection options inside each JSON entry')
        result = batch_selections(value, args.path, requests, parser)
    else:
        result = read_selection(value, args, parser)
    print(json.dumps(result, separators=(',', ':')))


if __name__ == '__main__':
    main()
