"""Optional local PP-OCRv6 small weights. No downloads or imports from the source installation."""
from functools import lru_cache
import hashlib
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from tempfile import TemporaryDirectory


DIRECTORY = Path(__file__).resolve().parent / 'oksp_models'
FILES = {
    'det/det.onnx': (9880512, 'd73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e'),
    'rec/rec.onnx': (21159378, '5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634'),
    'ppocrv6_dict.txt': (74947, 'b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d'),
}
DEFAULT = 'default'
V6 = 'ppocrv6-small'


def checked(root, name):
    size, digest = FILES[name]
    path = root/name
    if not path.is_file() or path.resolve() != path or path.stat().st_size != size:
        raise ValueError('不支持的本地 OCR 文件 '+name)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('本地 OCR 文件校验失败 '+name)
    return data


def install(source):
    """Copy three validated data files only, into an absent private directory."""
    source = Path(source).resolve(strict=True)
    if DIRECTORY.exists():
        raise FileExistsError('已有本地 OCR 配置，未覆盖')
    with TemporaryDirectory(dir=DIRECTORY.parent) as temp:
        folder = Path(temp)/'checked'
        for name in FILES:
            data = checked(source, name)
            path = folder/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        folder.rename(DIRECTORY)
    optional.cache_clear()


@lru_cache(maxsize=1)
def optional():
    """Only the bundled RapidOCR version is calibrated for this alternate detector."""
    if not DIRECTORY.is_dir():
        return None
    try:
        if version('rapidocr-onnxruntime') != '1.2.3':
            return None
        for name in FILES:
            checked(DIRECTORY, name)
    except (PackageNotFoundError, ValueError, OSError):
        return None
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR(use_angle_cls=False, det_model_path=str(DIRECTORY/'det/det.onnx'),
                      det_limit_side_len=448)
    # This release accepts keys_path on the recognizer, not the outer constructor.
    config = dict(model_path=str(DIRECTORY/'rec/rec.onnx'), keys_path=str(DIRECTORY/'ppocrv6_dict.txt'),
                  rec_img_shape=[3, 48, 320], rec_batch_num=6, use_cuda=False)
    engine.text_recognizer = type(engine.text_recognizer)(config)
    return engine


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='导入本机 OK-SP 使用的 PP-OCRv6 small 模型目录')
    parser.add_argument('source', type=Path)
    install(parser.parse_args().source)
    print('已验证并导入本地检测模型、识别模型和字典。')
