import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.aggregation import Aggregator, clip_by_median_norm
from src.analyze_full_backdoor import aggregate_rows as aggregate_full_rows
from src.analyze_full_backdoor import paired_rows as pair_full_rows
from src.analyze_full_matrix import source_for_seed as full_matrix_source
from src.attacks import (
    mimic_update,
    shadow_update,
    tamper_update,
    update_visibility_metrics,
)
from src.data import (
    ArrayImageDataset,
    ClientDataset,
    add_trigger,
    dirichlet_partition,
    load_cifar10,
)
from src.run_ft_gate import GateCondition, build_command, parse_condition, parse_scenario, run_name
from src.run_classic_panel import (
    build_command as build_classic_command,
    parse_args as parse_classic_args,
    run_name as classic_run_name,
)


class AggregationTests(unittest.TestCase):
    def test_median_norm_clip(self):
        deltas = torch.tensor([[3.0, 4.0], [6.0, 8.0], [1.0, 0.0], [0.0, 2.0]])  # norms 5,10,1,2
        clipped, raw, threshold = clip_by_median_norm(deltas)
        self.assertEqual(raw.tolist(), [5.0, 10.0, 1.0, 2.0])
        self.assertAlmostEqual(float(threshold), 3.5)
        for actual, expected in zip(clipped.norm(dim=1).tolist(), [3.5, 3.5, 1.0, 2.0]):
            self.assertAlmostEqual(actual, expected, places=5)

    def test_fedavg_is_sample_weighted(self):
        deltas = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        result = Aggregator("fedavg", 2).aggregate([0, 1], deltas, [1, 3])
        self.assertTrue(torch.allclose(result.delta, torch.tensor([0.25, 1.5])))
        self.assertAlmostEqual(result.diagnostics[0]["agg_weight"], 0.25)
        self.assertIsNone(result.diagnostics[0]["pre_fallback_candidate"])
        self.assertIsNone(result.diagnostics[0]["fallback_used"])

    def test_fedtrust_rejects_sign_flipped_client(self):
        torch.manual_seed(7)
        base = torch.randn(64)
        benign = [base + 0.03 * torch.randn(64) for _ in range(5)]
        deltas = torch.stack(benign + [-base], dim=0)
        aggregator = Aggregator("fedtrust", 6, vote_cos_threshold=0.5, kd=2.5)
        result = aggregator.aggregate(list(range(6)), deltas, [100] * 6)
        attacker = result.diagnostics[-1]
        self.assertTrue(attacker["flagged"])
        self.assertEqual(attacker["agg_weight"], 0.0)
        self.assertEqual(attacker["votes"], 1.0)
        self.assertFalse(attacker["pre_fallback_candidate"])
        self.assertFalse(attacker["fallback_used"])
        self.assertEqual(sum(d["agg_weight"] for d in result.diagnostics[5:]), 0.0)
        self.assertTrue(all(not d["flagged"] for d in result.diagnostics[:5]))
        self.assertTrue(all(d["pre_fallback_candidate"] for d in result.diagnostics[:5]))
        self.assertGreater(result.delta.norm().item(), 0.0)

    def test_fedtrust_tracks_reputation_across_rounds(self):
        torch.manual_seed(3)
        base = torch.randn(16)
        deltas = torch.stack([base, base, base, -base])
        aggregator = Aggregator("fedtrust", 4, vote_cos_threshold=0.5, kd=2.5, reputation_lambda=0.7)
        first = aggregator.aggregate([0, 1, 2, 3], deltas, [1, 1, 1, 1])
        first_rep = first.diagnostics[-1]["reputation"]
        second = aggregator.aggregate([0, 1, 2, 3], deltas, [1, 1, 1, 1])
        self.assertAlmostEqual(second.diagnostics[-1]["reputation"], 0.7 * first_rep, places=6)
        self.assertTrue(second.diagnostics[-1]["flagged"])

    def test_fedtrust_records_empty_candidate_fallback(self):
        deltas = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        aggregator = Aggregator("fedtrust", 4, vote_cos_threshold=0.5, kd=2.5)
        result = aggregator.aggregate([0, 1, 2, 3], deltas, [1, 1, 1, 1])
        diagnostics = result.diagnostics
        self.assertTrue(all(not d["vote_ok"] for d in diagnostics))
        self.assertTrue(all(not d["pre_fallback_candidate"] for d in diagnostics))
        self.assertTrue(all(d["fallback_used"] for d in diagnostics))
        self.assertEqual(sum(d["in_candidates"] for d in diagnostics), 2)
        self.assertEqual(sum(d["flagged"] for d in diagnostics), 2)
        self.assertEqual(sum(d["agg_weight"] for d in diagnostics if not d["flagged"]), 1.0)

    def test_fedtrust_all_client_fallback_is_opt_in(self):
        deltas = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        aggregator = Aggregator(
            "fedtrust", 4, vote_cos_threshold=0.5, kd=2.5, fallback_policy="all"
        )
        result = aggregator.aggregate([0, 1, 2, 3], deltas, [1, 1, 1, 1])
        diagnostics = result.diagnostics
        self.assertTrue(all(not d["vote_ok"] for d in diagnostics))
        self.assertTrue(all(not d["pre_fallback_candidate"] for d in diagnostics))
        self.assertTrue(all(d["fallback_used"] for d in diagnostics))
        self.assertEqual(sum(d["in_candidates"] for d in diagnostics), 4)
        self.assertTrue(all(not d["flagged"] for d in diagnostics))
        self.assertAlmostEqual(sum(d["agg_weight"] for d in diagnostics), 1.0)
        with self.assertRaises(ValueError):
            Aggregator("fedtrust", 4, fallback_policy="unknown")


class PartitionTests(unittest.TestCase):
    def test_dirichlet_is_complete_and_nonempty(self):
        labels = [i % 10 for i in range(400)]
        parts = dirichlet_partition(labels, num_clients=6, alpha=0.5, seed=42)
        self.assertEqual(len(parts), 6)
        self.assertTrue(all(len(part) > 0 for part in parts))
        flat = [index for part in parts for index in part]
        self.assertEqual(len(flat), len(labels))
        self.assertEqual(set(flat), set(range(len(labels))))


class DataAndAttackTests(unittest.TestCase):
    def test_add_trigger_only_changes_patch(self):
        normalized = torch.zeros(3, 8, 8)
        triggered = add_trigger(normalized, patch_size=2)
        self.assertEqual(triggered.shape, normalized.shape)
        self.assertTrue(torch.count_nonzero(normalized) == 0)
        self.assertTrue(torch.count_nonzero(triggered[..., :-2, :-2]) == 0)
        expected = (1.0 - torch.tensor([0.4914, 0.4822, 0.4465])) / torch.tensor(
            [0.2470, 0.2435, 0.2616]
        )
        self.assertTrue(torch.allclose(triggered[:, -2:, -2:], expected[:, None, None].expand(-1, 2, 2)))

    def test_client_dataset_poison_and_label_shift(self):
        images = torch.zeros(4, 3, 16, 16, dtype=torch.uint8)
        labels = torch.tensor([0, 1, 2, 3])
        base = ArrayImageDataset(images, labels)
        poisoned = ClientDataset(base, [0, 1, 2, 3], poison_ratio=0.5, poison_target=7, patch_size=4)
        self.assertEqual(len(poisoned.poison_positions), 2)
        self.assertEqual(sum(poisoned[i][1] == 7 for i in range(4)), 2)
        for i in range(4):
            image, label = poisoned[i]
            if i in poisoned.poison_positions:
                self.assertEqual(label, 7)
                self.assertTrue(torch.allclose(image[:, -4:, -4:], add_trigger(base[i][0])[:, -4:, -4:]))
            else:
                self.assertEqual(label, [0, 1, 2, 3][i])
        shifted = ClientDataset(base, [0, 1, 2, 3], label_shift=1)
        self.assertEqual([shifted[i][1] for i in range(4)], [1, 2, 3, 4])

    def test_update_tampering(self):
        delta = torch.tensor([3.0, 4.0])
        self.assertTrue(torch.equal(tamper_update(delta, mode="scale", update_scale=5.0), delta * 5.0))
        self.assertTrue(torch.equal(tamper_update(delta, mode="sign_flip"), -delta))
        torch.manual_seed(0)
        noisy = tamper_update(delta, mode="noise", noise_scale=0.5)
        self.assertEqual(noisy.shape, delta.shape)
        self.assertTrue(bool(torch.isfinite(noisy).all()))
        self.assertFalse(bool(torch.equal(noisy, delta)))

    def test_shadow_update_is_shared_and_norm_bounded(self):
        torch.manual_seed(0)
        base = torch.linspace(0.5, 1.5, 48)
        honest = base + 0.05 * torch.randn(5, 48)
        attack = shadow_update(honest, num_attackers=2, z=0.8, budget_quantile=0.5)
        self.assertEqual(tuple(attack.shape), (2, 48))
        self.assertTrue(bool(torch.isfinite(attack).all()))
        self.assertTrue(torch.allclose(attack[0], attack[1]))
        budget = float(honest.norm(dim=1).quantile(0.5))
        self.assertLessEqual(float(attack.norm(dim=1).max()), budget + 1e-5)

        expected = honest.mean(dim=0) + 0.8 * honest.std(dim=0, unbiased=False)
        expected_norm = expected.norm()
        if float(expected_norm) > budget:
            expected = expected * (budget / expected_norm)
        self.assertTrue(torch.allclose(attack[0], expected, atol=1e-6))

    def test_shadow_with_zero_z_follows_honest_mean(self):
        torch.manual_seed(1)
        honest = torch.randn(5, 32)
        attack = shadow_update(honest, num_attackers=2, z=0.0, budget_quantile=0.5)
        mean = honest.mean(dim=0)
        expected = mean * min(1.0, float(honest.norm(dim=1).quantile(0.5) / mean.norm()))
        self.assertTrue(torch.allclose(attack[0], expected, atol=1e-6))
        self.assertGreater(float(torch.nn.functional.cosine_similarity(attack[0:1], mean[None], dim=1)), 0.99)

    def test_mimic_update_copies_most_central_benign(self):
        honest = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]])
        attack = mimic_update(honest, num_attackers=2)
        self.assertEqual(tuple(attack.shape), (2, 2))
        unit = honest / honest.norm(dim=1, keepdim=True)
        cosine = unit @ unit.T
        peer_cosine = (cosine.sum(dim=1) - 1.0) / (len(honest) - 1)
        chosen_index = int((peer_cosine + 1e-8 * honest.norm(dim=1)).argmax())
        self.assertTrue(torch.allclose(attack[0], honest[chosen_index]))
        self.assertTrue(torch.allclose(attack[1], attack[0]))

    def test_update_visibility_metrics(self):
        uploaded = torch.tensor([[1.0, 0.0], [2.0, 0.0], [4.0, 0.0], [3.0, 0.0]])
        metrics = update_visibility_metrics(uploaded, [False, False, False, True])
        self.assertAlmostEqual(metrics["malicious_norm_ratio"], 1.5, places=6)
        self.assertAlmostEqual(metrics["malicious_cos_honest_mean"], 1.0, places=6)
        self.assertAlmostEqual(metrics["malicious_max_benign_cos"], 1.0, places=6)
        flipped = torch.tensor([[1.0, 0.0], [2.0, 0.0], [4.0, 0.0], [-3.0, 0.0]])
        metrics = update_visibility_metrics(flipped, [False, False, False, True])
        self.assertAlmostEqual(metrics["malicious_cos_honest_mean"], -1.0, places=6)
        self.assertAlmostEqual(metrics["malicious_max_benign_cos"], -1.0, places=6)
        blank = update_visibility_metrics(uploaded[:2], [False, False])
        self.assertTrue(all(value is None for value in blank.values()))

    def test_stealth_updates_reject_nonfinite_input(self):
        bad = torch.tensor([[1.0, float("nan")], [1.0, 2.0]])
        with self.assertRaises(ValueError):
            shadow_update(bad, 1)
        with self.assertRaises(ValueError):
            mimic_update(bad, 1)

    def test_fake_cifar_batches_are_read_correctly(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch_dir = Path(tmp) / "cifar-10-batches-py"
            batch_dir.mkdir()
            rng = np.random.default_rng(0)
            payloads = {}
            for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
                payloads[name] = {
                    b"data": rng.integers(0, 256, size=(2, 3 * 32 * 32), dtype=np.uint8),
                    b"labels": [0, 1],
                }
                with (batch_dir / name).open("wb") as file:
                    pickle.dump(payloads[name], file)
            train_x, train_y, test_x, test_y = load_cifar10(tmp)
            self.assertEqual(tuple(train_x.shape), (10, 3, 32, 32))
            self.assertEqual(tuple(train_y.shape), (10,))
            self.assertEqual(tuple(test_x.shape), (2, 3, 32, 32))
            self.assertEqual(tuple(test_y.shape), (2,))
            self.assertEqual(train_x.dtype, torch.uint8)
            self.assertTrue(torch.equal(train_y, torch.tensor([0, 1] * 5)))
            self.assertTrue(torch.equal(test_y, torch.tensor([0, 1])))


class FedTrustGateRunnerTests(unittest.TestCase):
    def test_condition_labels_round_trip(self):
        voted = parse_condition("votes0p25_kd2p5")
        self.assertEqual(voted, GateCondition("votes0p25_kd2p5", True, 0.25, 2.5))
        all_fallback = parse_condition("votes0p5_kd2p5_fball")
        self.assertEqual(all_fallback.fallback_policy, "all")
        self.assertEqual(all_fallback.vote_cos_threshold, 0.5)
        self.assertEqual(all_fallback.kd, 2.5)
        no_votes = parse_condition("novotes_kd1p0")
        self.assertEqual(no_votes, GateCondition("novotes_kd1p0", False, None, 1.0))
        self.assertEqual(parse_scenario("clean"), ("none", None))
        self.assertEqual(parse_scenario("z4"), ("stealth", 4.0))
        self.assertEqual(parse_scenario("z0p5"), ("stealth", 0.5))
        for bad in ("votes2p0_kd2p5", "votes0p25_kdm1p0", "novotes", "kd2p5"):
            with self.assertRaises(ValueError):
                parse_condition(bad)
        with self.assertRaises(ValueError):
            parse_scenario("none")

    def test_commands_forward_gate_settings(self):
        no_votes = parse_condition("novotes_kd1p0")
        command = build_command(no_votes, "z4", 2, 1, "results/a_diag", "run", overwrite=False)
        for flag, value in (("--no-ft-votes", None), ("--kd", "1.0"), ("--stealth-z", "4.0"), ("--seed", "2")):
            self.assertIn(flag, command)
            if value is not None:
                self.assertEqual(command[command.index(flag) + 1], value)
        self.assertNotIn("--ft-votes", command)
        self.assertNotIn("--overwrite", command)
        voted = parse_condition("votes0p25_kd2p5")
        clean_command = build_command(voted, "clean", 0, 1, "results/a_diag", "clean", overwrite=True)
        for flag, value in (("--ft-votes", None), ("--vote-cos-threshold", "0.25")):
            self.assertIn(flag, clean_command)
            if value is not None:
                self.assertEqual(clean_command[clean_command.index(flag) + 1], value)
        self.assertNotIn("--no-ft-votes", clean_command)
        self.assertEqual(clean_command[clean_command.index("--attack") + 1], "none")
        self.assertIn("--overwrite", clean_command)
        self.assertEqual(run_name(voted, "z4", 2), "votes0p25_kd2p5_z4_s2")
        all_fallback = parse_condition("votes0p5_kd2p5_fball")
        fallback_command = build_command(all_fallback, "clean", 0, 1, "results/a_diag", "fallback")
        self.assertEqual(fallback_command[fallback_command.index("--ft-fallback") + 1], "all")


class ClassicPanelRunnerTests(unittest.TestCase):
    def test_classic_commands_use_same_protocol_and_explicit_fallback(self):
        args = parse_classic_args(["--seeds", "3", "--attacks", "label_flip", "update", "backdoor"])
        self.assertEqual(args.ft_fallback, "all")
        self.assertEqual(args.rounds, 20)
        self.assertEqual(args.local_epochs, 1)
        self.assertEqual(args.max_train_samples, 12000)
        self.assertEqual(classic_run_name("update", "fedtrust", 3), "update_fedtrust_s3")

        command = build_classic_command(args, 3, "label_flip", "fedtrust")
        for flag, value in (
            ("--attack", "label_flip"),
            ("--aggregation", "fedtrust"),
            ("--malicious-clients", "2"),
            ("--num-clients", "8"),
            ("--seed", "3"),
            ("--ft-fallback", "all"),
            ("--label-flip-shift", "1"),
        ):
            self.assertEqual(command[command.index(flag) + 1], value)

        update = build_classic_command(args, 0, "update", "median")
        self.assertEqual(update[update.index("--update-mode") + 1], "scale")
        self.assertEqual(update[update.index("--update-scale") + 1], "5.0")
        self.assertEqual(update[update.index("--aggregation") + 1], "median")

        backdoor = build_classic_command(args, 1, "backdoor", "multi_krum")
        self.assertEqual(backdoor[backdoor.index("--backdoor-target") + 1], "0")
        self.assertEqual(backdoor[backdoor.index("--backdoor-ratio") + 1], "0.3")
        self.assertEqual(backdoor[backdoor.index("--backdoor-patch") + 1], "4")

    def test_classic_runner_can_add_clean_full_data_anchor(self):
        args = parse_classic_args([
            "--seeds", "0", "--attacks", "none", "backdoor",
            "--max-train-samples", "0", "--max-test-samples", "0",
            "--results-dir", "results/a_full_anchor",
        ])
        self.assertEqual(args.attacks, ["none", "backdoor"])
        self.assertEqual(args.max_train_samples, 0)
        self.assertEqual(args.max_test_samples, 0)
        command = build_classic_command(args, 0, "none", "fedtrust")
        for flag, value in (
            ("--attack", "none"),
            ("--max-train-samples", "0"),
            ("--max-test-samples", "0"),
            ("--ft-fallback", "all"),
            ("--results-dir", "results/a_full_anchor"),
        ):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertEqual(parse_classic_args([]).attacks, ["label_flip", "update", "backdoor"])


class FullMatrixAnalysisTests(unittest.TestCase):
    def test_full_matrix_sources_reuse_only_matching_controls(self):
        anchor = Path("anchor")
        backdoor = Path("backdoor")
        other = Path("other")
        kwargs = {"anchor_dir": anchor, "backdoor_dir": backdoor, "other_dir": other}
        for attack in ("none", "label_flip", "update", "backdoor"):
            self.assertEqual(full_matrix_source(0, attack, **kwargs), anchor)
        for attack in ("none", "backdoor"):
            self.assertEqual(full_matrix_source(1, attack, **kwargs), backdoor)
            self.assertEqual(full_matrix_source(2, attack, **kwargs), backdoor)
        for attack in ("label_flip", "update"):
            self.assertEqual(full_matrix_source(1, attack, **kwargs), other)
            self.assertEqual(full_matrix_source(2, attack, **kwargs), other)
        with self.assertRaises(ValueError):
            full_matrix_source(1, "unknown", **kwargs)
        with self.assertRaises(ValueError):
            full_matrix_source(3, "none", **kwargs)

        extension = Path("extension")
        extended = {**kwargs, "extension_dir": extension}
        for seed in (3, 4):
            for attack in ("none", "label_flip", "update", "backdoor"):
                self.assertEqual(full_matrix_source(seed, attack, **extended), extension)
        with self.assertRaises(ValueError):
            full_matrix_source(5, "none", **extended)

    def test_full_matrix_pairs_and_summarizes_non_backdoor_attacks(self):
        methods = ("fedavg", "median", "trimmed_mean", "multi_krum", "fedtrust")
        attacks = ("none", "label_flip")
        seeds = (0, 1, 2)
        clean_acc = {0: 0.70, 1: 0.72, 2: 0.71}
        attack_delta = {0: -0.02, 1: -0.02, 2: -0.03}
        runs = []
        for method in methods:
            for seed in seeds:
                for attack in attacks:
                    acc = clean_acc[seed] + (attack_delta[seed] if attack != "none" else 0.0)
                    runs.append(
                        {
                            "attack": attack,
                            "aggregation": method,
                            "seed": seed,
                            "clean_acc_final": acc,
                            "asr_final": None,
                            "fallback_rounds": 0,
                            "mean_pre_fallback_candidate_rate_malicious": None,
                            "mean_pre_fallback_candidate_rate_benign": None,
                            "mean_flagged_rate_malicious": None,
                            "mean_flagged_rate_benign": None,
                            "mean_malicious_weight_share": None,
                            "mean_malicious_norm_ratio": None,
                            "mean_malicious_cos_honest_mean": None,
                            "mean_malicious_max_benign_cos": None,
                            "duration_sec": 1.0,
                            "_dir": Path("synthetic"),
                        }
                    )
        per_seed = pair_full_rows(runs, attacks=attacks, seeds=seeds)
        self.assertEqual(len(per_seed), 2 * 5 * 3)
        aggregate = aggregate_full_rows(per_seed, attacks=attacks, seeds=seeds)
        label = next(
            row for row in aggregate if row["attack"] == "label_flip" and row["method"] == "fedavg"
        )
        self.assertEqual(label["n_seeds"], 3)
        self.assertAlmostEqual(label["clean_acc_mean"], (0.68 + 0.70 + 0.68) / 3)
        self.assertAlmostEqual(label["delta_acc_mean_pp"], 100.0 * (-0.02 - 0.02 - 0.03) / 3)
        self.assertAlmostEqual(label["delta_acc_std_pp"], 100.0 * 0.005773502691896258)
        self.assertEqual(label["asr_mean"], "")
        self.assertEqual(label["malicious_weight_share_mean"], "")


if __name__ == "__main__":
    unittest.main()
