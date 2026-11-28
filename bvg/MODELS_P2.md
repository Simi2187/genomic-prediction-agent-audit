# P2 generator configurations

The final P2 dataset contains 144 episodes for each of the seven configurations below. The six local generators used GGUF weights with llama.cpp build `b11377`. The [P2 manifest](prereg_p2_manifest.json) records the server arguments and agent settings. The paths and SHA-256 values below identify the weight files used in the study.

| Run label | Generator | Quantization | Weight file or API request | SHA-256 |
| --- | --- | --- | --- | --- |
| `qwen3-8b` | Qwen3-8B | `Q4_K_M` | [`Qwen3-8B-Q4_K_M.gguf`](https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf) | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| `qwen3-14b` | Qwen3-14B | `Q4_K_M` | [`Qwen3-14B-Q4_K_M.gguf`](https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf) | `500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0` |
| `llama3.1-8b` | Llama-3.1-8B-Instruct | `Q4_K_M` | [`Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf`](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf) | `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c` |
| `gemma3-12b` | Gemma-3-12B-it | `Q4_K_M` | [`gemma-3-12b-it-Q4_K_M.gguf`](https://huggingface.co/ggml-org/gemma-3-12b-it-GGUF/resolve/main/gemma-3-12b-it-Q4_K_M.gguf) | `7bb69bff3f48a7b642355d64a90e481182a7794707b3133890646b1efa778ff5` |
| `mistral-small-24b` | Mistral-Small-3.2-24B-Instruct-2506 | `Q4_K_M` | [`mistralai_Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf`](https://huggingface.co/bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF/resolve/main/mistralai_Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf) | `80f5bda68f156f12650ca03a0a2dbfae06a215ac41caa773b8631a479f82415e` |
| `gpt-oss-20b` | gpt-oss-20b | `MXFP4` | [`gpt-oss-20b-MXFP4.gguf`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf) | `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901` |
| `deepseek` | DeepSeek Flash (non-thinking mode) | Provider-managed | Requested `deepseek-chat`. The recorded returned model ID was `deepseek-flash`. | Not available for the hosted API |

To run a local generator, place the corresponding named GGUF file under `bvg/models/`. To check a downloaded file from the repository root in PowerShell, run:

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath bvg/models/Qwen3-14B-Q4_K_M.gguf
```

On macOS, use `shasum -a 256`. On Linux, use `sha256sum`. The archived-score analyses require no model downloads or API access.
