"""Select an available NVIDIA accelerator, preferring the user's RTX 4050."""
def choose_device(torch):
    try:
        if not torch.cuda.is_available():return 'cpu','CPU'
        candidates=[(index,torch.cuda.get_device_name(index)) for index in range(torch.cuda.device_count())]
        if not candidates:return 'cpu','CPU'
        return next((item for item in candidates if 'RTX 4050' in item[1].upper()),candidates[0])
    except (RuntimeError,AssertionError,OSError):
        return 'cpu','CPU（GPU 無法初始化，已自動切換）'


def is_cuda_error(error):
    message=str(error).lower()
    return any(word in message for word in ('cuda','cudnn','cublas','nvidia','out of memory','device-side','no kernel image','driver'))
