"""Standalone SpargeAttn CUDA regression. Run asynchronously on SM89 or SM120."""
import hashlib
import json
import os
import torch
from spas_sage_attn import _fused, _qattn


def operations():
    def full(shape, value=1, dtype=torch.float16):
        return torch.full(shape, value, dtype=dtype, device='cuda')

    shape = (1, 1, 256, 64)
    transposed = (1, 1, 64, 256)
    x, y = full(shape), full(transposed)
    v = full(transposed).to(torch.float8_e4m3fn)
    vs = full((1, 1, 64), dtype=torch.float32)
    q = full(shape, 0, torch.int8)
    k = q.clone()
    lut = full((1, 1, 2, 4), 0, torch.int32)
    counts = full((1, 1, 2), 1, torch.int32)
    qs = full((1, 1, 2), dtype=torch.float32)
    ks = full((1, 1, 4), dtype=torch.float32)
    out = full(shape, 0)
    attn = _qattn.qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale
    return [('transpose', x, (y,), lambda: _fused.transpose_pad_permute_cuda(x, y, 1)),
            ('quant', y, (v, vs), lambda: _fused.scale_fuse_quant_cuda(y, v, vs, 256, 2.25, 1)),
            ('attention', vs, (out,), lambda: attn(q, k, v, out, lut, counts, qs, ks, vs, 1, 0, 1, 0.125))]


def run():
    if os.getenv('CUDA_LAUNCH_BLOCKING', '0') != '0':
        raise RuntimeError('Disable CUDA_LAUNCH_BLOCKING to test stream ordering')
    producer, op, consumer = (torch.cuda.Stream() for _ in range(3))
    default = torch.cuda.default_stream()
    assert len({s.cuda_stream for s in (producer, op, consumer, default)}) == 4
    failures = []
    # Keep every allocation alive through device synchronization, including
    # the broken build's stray default-stream work. No allocator reuse race.
    for name, src, dst, launch in operations():
        def snapshot():
            return [d.view(torch.uint8).clone() for d in dst]

        src.fill_(2)
        torch.cuda.synchronize()
        launch()
        torch.cuda.synchronize()
        assert all(t.float().isfinite().all() and t.float().abs().sum() > 0 for t in dst)
        ref = snapshot()
        src.fill_(1)
        launch()
        torch.cuda.synchronize()
        assert any(not torch.equal(a, b) for a, b in zip(ref, snapshot()))
        for stream, trials in ((default, 16), (op, 100)):
            bad = []
            for i in range(trials):
                src.fill_(1)
                for d in dst:
                    d.view(torch.uint8).zero_()
                torch.cuda.synchronize()
                with torch.cuda.stream(producer):
                    torch.cuda._sleep(5000000)  # widen stale-input window, not a dependency
                    src.fill_(2)
                    ready = producer.record_event()
                with torch.cuda.stream(stream):
                    stream.wait_event(ready)
                    launch()
                    done = stream.record_event()
                with torch.cuda.stream(consumer):
                    consumer.wait_event(done)
                    observed = snapshot()
                torch.cuda.synchronize()
                if any(not torch.equal(a, b) for a, b in zip(ref, observed)):
                    bad.append(i)
            print(json.dumps(dict(op=name, default=stream == default, trials=trials, failed=bad,
                                  reference=[hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest() for t in ref])))
            if bad:
                failures.append((name, len(bad)))
        # Only opt in after patching: the original extension could launch
        # against foreign pointers on the wrong GPU.
        if os.getenv('TEST_PATCHED_MULTI_GPU') == '1':
            assert torch.cuda.device_count() > 1
            for d in dst:
                d.view(torch.uint8).zero_()
            torch.cuda.synchronize(0)
            with torch.cuda.device(1):
                launch()
                assert torch.cuda.current_device() == 1
            torch.cuda.synchronize(0)
            assert all(torch.equal(a, b) for a, b in zip(ref, snapshot()))
    print(json.dumps({'multi_gpu': os.getenv('TEST_PATCHED_MULTI_GPU') == '1'}))
    return failures


if __name__ == '__main__':
    with torch.cuda.device(0):
        failures = run()
    if failures:
        raise AssertionError(failures)
