"""benchmark 工具封装。

基于 triton.testing.do_bench：自动 warmup + 多次计时 + 同步，返回毫秒。
"""
from triton.testing import do_bench


def bench(fn, warmup=25, rep=100):
    """对 fn 计时，返回毫秒。"""
    return do_bench(fn, warmup=warmup, rep=rep)


def report(name, ms, flops=None, bytes_moved=None):
    """打印一行性能报告。

    flops: 每次调用的浮点操作数（用于 TFLOPS）
    bytes_moved: 每次调用搬运的字节数（用于 GB/s）
    """
    line = f"{name:22s}: {ms * 1e3:10.2f} us"
    if flops is not None:
        # do_bench 返回毫秒：TFLOPS = flops / (ms*1e-3) / 1e12 = flops/ms/1e9
        line += f"   {flops / ms / 1e9:8.2f} TFLOPS"
    if bytes_moved is not None:
        # GB/s = bytes / (ms*1e-3) / 1e9 = bytes/ms/1e6
        line += f"   {bytes_moved / ms / 1e6:8.2f} GB/s"
    print(line)
