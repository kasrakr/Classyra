import io

from pypdf import PdfReader

from classyra.services import charts, pdftext
from classyra.services.reports import to_pdf

PERSIAN = "آزمایش دسته‌بندی لباس‌های فارسی"


def test_persian_is_joined_wrapped_and_kept_out_of_question_marks():
    wrapped = pdftext.lines(" ".join([PERSIAN] * 6), 9, 200)
    assert len(wrapped) > 1 and all(rtl for _, rtl in wrapped)
    assert not any("?" in line for line, _ in wrapped)
    # Display order: the first word of the sentence ends up at the right end of the first line.
    assert wrapped[0][0].endswith(pdftext.shown("آزمایش"))
    assert pdftext.shown("run 1: " + PERSIAN).startswith("run 1: ")


def test_pdf_embeds_the_font_only_when_it_is_needed():
    content = [("h2", PERSIAN), ("list", ["کفش and 中"]), ("table", ["Metric", "Value"], [[PERSIAN, "0.5"]]),
               ("chart", {"id": "c", "title": PERSIAN, "kind": "bar", "labels": ["کفش"], "y_max": 1.0,
                          "series": [{"name": "F1", "values": [0.5]}]})]
    def fonts(data: bytes) -> str:
        page = PdfReader(io.BytesIO(data)).pages[0]
        return " ".join(str(f.get_object()["/BaseFont"]) for f in page["/Resources"]["/Font"].values())

    assert "Vazirmatn" in fonts(to_pdf(PERSIAN, content, "today"))
    assert "Vazirmatn" not in fonts(to_pdf("Run 1", [("note", "Café – plain")], "today"))
    assert "کفش" in charts.svg(content[-1][1])
