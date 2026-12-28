"""Process-local, fixed-shape CUDA Graph inference for stateless GPU operations."""
import torch


class GraphOptimizer:
    """Capture one callable with fixed CUDA tensor arguments and frozen parameters.

    Call under inference_mode. Output buffers are borrowed until next invocation.
    Caller must serialize use and keep model parameters and device unchanged.
    """
    def __init__(self, fn, *example):
        if not example or any(not x.is_cuda for x in example):
            raise ValueError('CUDA tensor inputs required')
        self.inputs = tuple(x.clone() for x in example)
        self.graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream(device=example[0].device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.inference_mode():
            for _ in range(3):
                fn(*self.inputs)
        torch.cuda.current_stream().wait_stream(side)
        with torch.inference_mode(), torch.cuda.graph(self.graph):
            self.output = fn(*self.inputs)

    def replay(self):
        """Replay with previously copied inputs; output buffers are reused."""
        self.graph.replay()
        return self.output

    def __call__(self, *args):
        if len(args) != len(self.inputs):
            raise ValueError('Input count changed')
        for dst, src in zip(self.inputs, args):
            if (src.shape, src.dtype, src.device) != (dst.shape, dst.dtype, dst.device):
                raise ValueError('Input signature changed; recapture required')
            dst.copy_(src)
        return self.replay()
