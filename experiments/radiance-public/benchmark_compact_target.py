"""Compare compact D7 sampling with pinned dense verification, including cutoff ties."""

import json
import statistics
import time

import torch
from compact_target_sampler import compact_verify
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample


def run():
    device = "cuda"
    vocab = 248320
    gpu = lambda vals, dtype: torch.tensor(vals, device=device, dtype=dtype)
    idx = gpu([0], torch.int32)
    expanded = gpu([0] * 8, torch.int32)
    local = gpu(list(range(8)), torch.int32)
    cu = gpu([0, 8], torch.int32)
    ks = gpu([40] * 8, torch.int32)
    ps = gpu([0.95] * 8, torch.float32)
    q_logits = torch.full((1, 7, vocab), -float("inf"), device=device)
    samples = {}
    for temperature, tied in ((0.0, False), (1.0, False), (1.0, True)):
        temp = gpu([temperature], torch.float32)
        passed = declined = 0
        elapsed = {"dense": [], "compact": []}
        torch.manual_seed(1521)
        for repeat in range(35):
            # Unique in each row; place proposal support inside and outside P.
            ids = torch.randperm(vocab, device=device)[:4096].reshape(8, 512)
            scores = torch.randn((8, 512), device=device)
            if tied:
                scores = (scores * 3).round() / 3
            scores = scores.to(torch.bfloat16)
            qids = ids[:7, :8].clone()
            qids[:, -1] = vocab - 1
            q_logits.fill_(-float("inf"))
            q_logits[0].scatter_(1, qids, torch.randn((7, 8), device=device))
            draft = torch.cat((idx, qids[:, 0])).long()
            if repeat % 4 == 0:
                draft[1:] = ids.gather(1, scores.argmax(1, keepdim=True)).flatten()[:7]
            pos = gpu(list(range(100 + repeat, 108 + repeat)), torch.int64)
            seed = gpu([73 + repeat], torch.int64)

            def dense():
                logits = torch.full((8, vocab), -float("inf"), device=device)
                logits.scatter_(1, ids, scores.float())
                if temperature:
                    logits = apply_top_k_top_p(logits, ks, ps, max_top_k=40)
                return rejection_sample(
                    logits,
                    q_logits,
                    draft,
                    cu,
                    pos,
                    idx,
                    expanded,
                    local,
                    temp,
                    seed,
                    7,
                    None,
                    use_fp64=False,
                    use_block_verification=False,
                )

            def compact():
                return compact_verify(
                    ids,
                    scores,
                    qids.unsqueeze(0),
                    q_logits,
                    draft,
                    pos,
                    idx,
                    temp,
                    seed,
                    top_k=ks,
                    top_p=ps,
                    temperature=temperature,
                )

            results = {}
            for name, f in (
                (("dense", dense), ("compact", compact))
                if repeat % 2
                else (("compact", compact), ("dense", dense))
            ):
                torch.cuda.synchronize()
                started = time.perf_counter()
                value = f()
                if value is None and name == "compact":
                    value = dense()
                    declined += 1
                torch.cuda.synchronize()
                if repeat >= 5:
                    elapsed[name].append((time.perf_counter() - started) * 1000)
                results[name] = value
            n = int(results["dense"][1][0])
            assert n == int(results["compact"][1][0]) and torch.equal(
                results["dense"][0][0, :n], results["compact"][0][0, :n]
            ), (repeat, n, temperature, tied)
            passed += 1
        samples[f"T={temperature} tied={tied}"] = dict(
            equivalent=passed,
            declined=declined,
            median_ms={k: statistics.median(v) for k, v in elapsed.items()},
        )
    return samples


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
