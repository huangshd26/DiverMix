"""Evaluation-only seed/Philox offset plan derived from a frozen reference stream."""
import struct


def cuda_state_bytes(seed, offset):
    for value in [seed, offset]:
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < 2**64:
            raise ValueError('Expected uint64 seed and offset')
    if offset % 4:
        raise ValueError('CUDA reference offset must be a multiple of four')
    return list(struct.pack('<QQ', seed, offset))


def decode_cuda_state(values):
    if len(values) != 16 or any(not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 255 for v in values):
        raise ValueError('Expected a 16-byte CUDA RNG state')
    return struct.unpack('<QQ', bytes(values))


def build_reference_plan(task_order, mapping, records):
    if len(task_order) != len(set(task_order)) or set(task_order) != set(mapping) or set(mapping) != set(records):
        raise ValueError('Reference task identity mismatch')
    plan, boundaries, cumulative = {}, {}, 0
    for task in task_order:
        if len(mapping[task]) != len(records[task]):
            raise ValueError('Reference row count mismatch')
        for index, (rid, row) in enumerate(zip(mapping[task], records[task])):
            n = row['generated_tokens']
            if rid in plan or row['index'] != index or not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 256 or len(row['output_tokens']) != n:
                raise ValueError('Invalid or duplicate reference record')
            plan[rid] = dict(task=task, index=index, seed=0, start_offset=4*cumulative,
                             reference_generated_tokens=n, cumulative_tokens_before=cumulative)
            cumulative += n
        boundaries[task] = 4*cumulative
    return plan, boundaries
