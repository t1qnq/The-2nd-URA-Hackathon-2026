from ura_ocr.cache import cache_path_for_image, load_or_run_ocr, read_ocr_cache, write_ocr_cache
from ura_ocr.ocr import OcrBox, OcrResult


def _result(image_id: str = "img_0001") -> OcrResult:
    return OcrResult(
        image_id=image_id,
        boxes=[OcrBox("Vinamilk", 0.9, [[0, 0], [1, 0], [1, 1], [0, 1]], "test")],
        engine="test",
        runtime_sec=0.5,
    )


def test_cache_path_for_image_uses_safe_json_name(tmp_path):
    path = cache_path_for_image(tmp_path, "folder/img 0001", "paddle:original", config_hash="v1")
    assert path.parent == tmp_path / "paddle_original"
    assert path.name == "folder_img_0001.paddle_original.v1.json"


def test_ocr_cache_round_trips_result(tmp_path):
    path = write_ocr_cache(tmp_path, _result(), config_hash="default")
    loaded = read_ocr_cache(path)

    assert path.name == "img_0001.test.default.json"
    assert loaded == _result()


def test_load_or_run_ocr_uses_cache_without_calling_runner(tmp_path):
    write_ocr_cache(tmp_path, _result(), config_hash="default")
    calls = []

    def runner() -> OcrResult:
        calls.append("called")
        return _result()

    loaded, from_cache = load_or_run_ocr(
        tmp_path,
        image_id="img_0001",
        engine="test",
        runner=runner,
        config_hash="default",
    )

    assert loaded == _result()
    assert from_cache is True
    assert calls == []
