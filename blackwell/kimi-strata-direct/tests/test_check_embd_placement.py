"""Checks scripts/check_embd_placement.py on small synthetic llama-server boot logs."""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_embd_placement.py"
spec = importlib.util.spec_from_file_location("check_embd_placement", SCRIPT)
cep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cep)

N_VOCAB, N_EMBD = 163840, 7168
Q6K_MIB = 918.75  # 163840 x 7168 at 210 B per 256 elements
DEVICES = ["CUDA0", "CUDA1", "CUDA2", "CUDA3"]


def boot_log(cpu_buffers=(Q6K_MIB, 1667.53, 1667.53), gpu_buffers=(5271.24, 4504.92, 4863.18, 24330.15),
             output_offloaded=True, overrides=(), offloaded=(94, 94), draft=True):
    out = [f"0.0 I llama_prepare_model_devices: using device {d} (GPU {i}) (0000:0{i}:00.0) - 23893 MiB free"
           for i, d in enumerate(DEVICES)]
    out += [f"0.1 I print_info: n_embd                = {N_EMBD}",
            "0.1 I print_info: n_layer               = 93",
            "0.1 I print_info: n_layer_all           = 93",
            "0.1 I print_info: n_embd_head_k         = 192",
            f"0.1 I print_info: n_vocab               = {N_VOCAB}",
            "0.1 I load_tensors: loading model tensors, this can take a while... (load_mode = mmap)"]
    out += [f"0.2 D llama_model_loader: tensor {name} ({mib} MiB {qtype}) buffer type overridden to {buf}"
            for name, mib, qtype, buf in overrides]
    if output_offloaded:
        out.append("1.0 I load_tensors: offloading output layer to GPU")
    out.append("1.0 I load_tensors: offloading 92 repeating layers to GPU")
    out.append(f"1.0 I load_tensors: offloaded {offloaded[0]}/{offloaded[1]} layers to GPU")
    out += [f"1.0 I load_tensors:   CPU_Mapped model buffer size = {m:8.2f} MiB" for m in cpu_buffers]
    out += [f"1.0 I load_tensors:        {d} model buffer size = {m:8.2f} MiB" for d, m in zip(DEVICES, gpu_buffers)]
    out.append("2.0 I llama_context: constructing llama_context")
    if draft:
        out += ["3.0 I common_speculative_init_result: loading draft model 'draft.gguf'",
                "3.1 I print_info: n_vocab               = 32000",
                "3.1 I load_tensors: loading model tensors, this can take a while... (load_mode = mmap)",
                "3.2 I load_tensors:   CPU_Mapped model buffer size =   918.75 MiB",
                "3.2 I load_tensors:        CUDA3 model buffer size =  2513.15 MiB"]
    return [line + "\n" for line in out]


def run(lines, *args):
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as fh:
        fh.writelines(lines)
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        code = cep.main([fh.name, *args])
    Path(fh.name).unlink()
    return code, stdout.getvalue()


class SizeTests(unittest.TestCase):
    def test_q6k_table_is_918_75_mib(self):
        self.assertEqual(cep.bytes_for(N_VOCAB, N_EMBD, "Q6_K"), 963_379_200)
        self.assertEqual(cep.bytes_for(N_VOCAB, N_EMBD, "Q6_K") / cep.MIB, Q6K_MIB)

    def test_default_slot_is_one_iq2_xxs_expert(self):
        # gate + up + down, 3584 x 3072 each, IQ2_XXS at 66 B per 256 elements
        self.assertEqual(cep.DEFAULT_SLOT_BYTES, 3 * 3584 * 3072 // 256 * 66)
        self.assertEqual(round(cep.DEFAULT_SLOT_BYTES / cep.MIB, 4), 8.1211)

    def test_q6k_table_is_113_slots(self):
        self.assertEqual(cep.bytes_for(N_VOCAB, N_EMBD, "Q6_K") // cep.DEFAULT_SLOT_BYTES, 113)


class PlacementTests(unittest.TestCase):
    def test_stage_layout_embd_on_cpu_and_head_on_last_card(self):
        report = cep.analyse(cep.parse_log(boot_log()), split=[12, 12, 13, 63])
        self.assertEqual(report["token_embd"]["placement"], "cpu")
        self.assertEqual(report["token_embd"]["type"], "Q6_K")
        self.assertEqual(report["token_embd"]["device"], "CPU_Mapped")
        self.assertEqual(report["slots_freed_by_moving_token_embd_to_cpu"], 0)
        self.assertEqual(report["output"], {"placement": "gpu", "device": "CUDA3", "slots_if_moved_to_cpu_same_type": 113})

    def test_override_line_to_gpu_counts_freed_slots(self):
        lines = boot_log(cpu_buffers=(1667.53,), overrides=[("token_embd.weight", 918, "q6_K", "CUDA0")])
        report = cep.analyse(cep.parse_log(lines))
        self.assertEqual(report["token_embd"]["placement"], "gpu")
        self.assertEqual(report["token_embd"]["device"], "CUDA0")
        self.assertEqual(report["slots_freed_by_moving_token_embd_to_cpu"], 113)

    def test_override_line_beats_buffer_sizes(self):
        lines = boot_log(overrides=[("token_embd.weight", 918, "q6_K", "CPU")])
        report = cep.analyse(cep.parse_log(lines))
        self.assertEqual(report["token_embd"]["placement"], "cpu")
        self.assertIn("override debug line", report["token_embd"]["evidence"])

    def test_no_matching_host_buffer_is_unknown(self):
        report = cep.analyse(cep.parse_log(boot_log(cpu_buffers=(1667.53, 920.00))))
        self.assertEqual(report["token_embd"]["placement"], "unknown")
        self.assertIn("token_embd", report["token_embd"]["evidence"])

    def test_draft_buffers_are_ignored(self):
        # the only 918.75 MiB host buffer belongs to the draft, after the target's llama_context
        report = cep.analyse(cep.parse_log(boot_log(cpu_buffers=(1667.53,))))
        self.assertEqual(report["token_embd"]["placement"], "unknown")

    def test_embd_type_restricts_the_match(self):
        report = cep.analyse(cep.parse_log(boot_log()), embd_type="Q8_0")
        self.assertEqual(report["token_embd"]["placement"], "unknown")
        self.assertEqual(report["token_embd"]["bytes"], N_VOCAB * N_EMBD // 32 * 34)

    def test_head_not_offloaded_flags_ambiguity(self):
        report = cep.analyse(cep.parse_log(boot_log(output_offloaded=False, offloaded=(93, 94))))
        self.assertEqual(report["output"]["placement"], "cpu")
        self.assertIn("may hold output.weight", report["token_embd"]["evidence"])

    def test_empty_log(self):
        report = cep.analyse(cep.parse_log([]))
        self.assertEqual(report["token_embd"]["placement"], "unknown")


class OutputDeviceTests(unittest.TestCase):
    def test_llama_cpp_layer_rule(self):
        self.assertEqual(cep.output_device(93, 94, [12, 12, 13, 63], DEVICES), "CUDA3")
        self.assertEqual(cep.output_device(93, 94, [1, 1, 1, 1], DEVICES), "CUDA3")
        self.assertEqual(cep.output_device(93, 94, [98, 2, 0, 0], DEVICES), "CUDA1")
        self.assertEqual(cep.output_device(93, 93, [1, 1, 1, 1], DEVICES), "CUDA3")
        self.assertEqual(cep.output_device(93, 0, [1, 1, 1, 1], DEVICES), None)


class CliTests(unittest.TestCase):
    def test_text_output_and_status(self):
        code, text = run(boot_log(), "--tensor-split", "12,12,13,63")
        self.assertEqual(code, 0)
        self.assertIn("token_embd.weight: CPU Q6_K, 918.75 MiB", text)
        self.assertIn("frees 0 hot expert slots", text)
        self.assertIn("output layer (lm_head): GPU on CUDA3", text)

    def test_json_output(self):
        code, text = run(boot_log(), "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(text)["token_embd"]["bytes"], 963_379_200)

    def test_unknown_exits_2(self):
        code, _ = run(boot_log(cpu_buffers=(1667.53,)))
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
