# Third-party notices: Infernix Windows release

Infernix is licensed under the Apache License 2.0 (`LICENSE`). The release package also contains or
is built from the components below. Each one's licence text is in the `licenses` folder of the
package, under the file name given here.

## Compiled into the executables

| Component | Origin | Licence | File in `licenses` |
|---|---|---|---|
| NInfer | [Neroued/ninfer](https://github.com/Neroued/ninfer), the engine Infernix is based on | Apache-2.0 | `Infernix-LICENSE.txt` |
| XGrammar (adapted) | [mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar) | Apache-2.0 | `xgrammar-LICENSE.txt`, `xgrammar-NOTICE.txt` |
| DLPack headers (via XGrammar) | [dmlc/dlpack](https://github.com/dmlc/dlpack) | Apache-2.0 | `dlpack-LICENSE.txt` |
| PicoJSON (via XGrammar) | [kazuho/picojson](https://github.com/kazuho/picojson) | BSD-2-Clause | `picojson-LICENSE.txt` |
| Jinja template engine (adapted) | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT; Unicode data under the Unicode licence | `llama-jinja-LICENSE.txt`, `llama-jinja-UNICODE-LICENSE.txt` |
| cpp-httplib | [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) | MIT | `cpp-httplib-LICENSE.txt` |
| JSON for Modern C++ | [nlohmann/json](https://github.com/nlohmann/json) | MIT | `nlohmann-json-LICENSE.txt` |
| toml++ | [marzer/tomlplusplus](https://github.com/marzer/tomlplusplus) | MIT | `tomlplusplus-LICENSE.txt` |
| spdlog, with its bundled {fmt} | [gabime/spdlog](https://github.com/gabime/spdlog), [fmtlib/fmt](https://github.com/fmtlib/fmt) | MIT | `spdlog-LICENSE.txt`, `fmt-LICENSE.txt` |
| utf8proc | [JuliaStrings/utf8proc](https://github.com/JuliaStrings/utf8proc) | MIT; Unicode data under the Unicode licence | `utf8proc-LICENSE.txt` |
| CUDA runtime (`cudart_static`) | NVIDIA CUDA Toolkit 13 | NVIDIA CUDA Toolkit EULA (the runtime is a redistributable component) | — |
| The launcher's web UI (in `infernix-launcher.exe`): React, React Router, TanStack Query and Virtual, Radix UI, Recharts (with its d3 modules), react-markdown with remark and rehype (unified), KaTeX, highlight.js, lucide-react, sonner, clsx, tailwind-merge, class-variance-authority, Tailwind CSS, and the packages they use (252 in all) | npm packages bundled by [`apps/launcher/web`](https://github.com/Wallawalla47/Infernix/tree/main/apps/launcher/web) | MIT, ISC, BSD-2-Clause, BSD-3-Clause, 0BSD and Apache-2.0 (each package's own) | `launcher-web-ui-LICENSES.txt` |

## Shipped as separate DLLs

| DLLs | Component | Licence | File in `licenses` |
|---|---|---|---|
| `avcodec-*.dll`, `avformat-*.dll`, `avutil-*.dll`, `swresample-*.dll`, `swscale-*.dll` | [FFmpeg](https://ffmpeg.org), built by vcpkg without GPL or non-free components | LGPL-2.1-or-later | `FFmpeg-LICENSE.txt` |
| `dav1d.dll` | [dav1d](https://code.videolan.org/videolan/dav1d) (AV1 decoding, for FFmpeg) | BSD-2-Clause, with parts under the ISC licence | `dav1d-LICENSE.txt` |
| `libcurl.dll` | [curl](https://curl.se) (TLS through Windows Schannel) | curl licence (MIT-style) | `curl-LICENSE.txt` |
| `z.dll` or `libz.dll` | [zlib](https://zlib.net) | zlib licence | `zlib-LICENSE.txt` |
| `jpeg62.dll` | [libjpeg-turbo](https://libjpeg-turbo.org) (JPEG image decoding) | IJG licence, BSD-3-Clause and zlib licence | `libjpeg-turbo-LICENSE.txt` |
| `pdfium.dll` | [PDFium](https://pdfium.googlesource.com/pdfium/) (PDF documents), the build of [bblanchon/pdfium-binaries](https://github.com/bblanchon/pdfium-binaries) without V8 and XFA; it contains FreeType, HarfBuzz, ICU, Little CMS, libjpeg-turbo, OpenJPEG, libpng, zlib, Abseil, Highway, simdutf, fast_float, Dragonbox, AGG and LLVM libc code | BSD-3-Clause (PDFium); MIT (the packaging); each contained component's own | `pdfium\` (one file per component, and `pdfium-binaries-LICENSE.txt`) |
| `msvcp140*.dll`, `vcruntime140*.dll` | Microsoft Visual C++ runtime, of the Visual Studio that built the release | Microsoft's licence terms for Visual Studio, whose list of distributable files names them | — |

FFmpeg is used only through its DLLs, unmodified by Infernix, so it can be replaced by another build
of the same FFmpeg major versions. Its corresponding source is published next to the Infernix
release as `ffmpeg-<version>-source.zip` (`ffmpeg-<version>-r<N>-source.zip` for port revision N): the FFmpeg source release and the vcpkg port (build
script and patches) that built these DLLs. The FFmpeg source is also available from
[ffmpeg.org](https://ffmpeg.org/download.html).

## Shipped as files

| Files | Component | Licence | Licence file |
|---|---|---|---|
| `chat_templates\qwen3_6.jinja`, `chat_templates\qwen3_8.jinja` | Chat templates derived from Qwen's ([Qwen](https://huggingface.co/Qwen)), with Infernix changes | Apache-2.0 | `chat_templates\LICENSE` |

## Not included

- The NVIDIA driver supplies `nvcuda.dll` and `nvml.dll`.
- Models are downloaded separately and carry their own licences (see each model card).
