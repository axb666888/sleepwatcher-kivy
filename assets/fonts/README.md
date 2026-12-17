# assets/fonts

`NotoSansSC-Regular.otf`（Noto Sans SC，SIL Open Font License 1.1，许可证见同目录 `OFL.txt`）
已内置在工程中，`main.py::register_cjk_font()` 优先加载它，保证 Android 各厂商系统与 PC 上中文字形一致。

若移除该字体文件，会自动回退到系统字体（Android 上的 NotoSansCJK / DroidSansFallback，Windows 的微软雅黑/黑体等）。
