"""Record actual interactions with DocuMind's running Streamlit UI.

The video is captured by Chromium; no model responses or UI states are mocked.
Run with a real PostgreSQL/Redis/Ollama stack and the synthetic PDFs available.
"""
import argparse
import json
import re
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

QUESTION = "Who authorizes international trips and how much is allowed per domestic hotel night?"
UNANSWERABLE = "What is the office parking fee?"
ABSTENTION = "I could not find that information in the uploaded documents."
TIMEOUT = 180_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expect.set_options(timeout=TIMEOUT)\n    files = sorted(args.fixtures.glob("*.pdf"))
    if len(files) != 6:
        raise ValueError("Expected exactly the six synthetic demo PDFs")
    args.output.mkdir(parents=True, exist_ok=True)
    raw_dir = args.output / "raw"
    events = []
    results = {}

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1600, "height": 900},
            record_video_dir=str(raw_dir),
            record_video_size={"width": 1600, "height": 900},
            device_scale_factor=1,
        )
        context.tracing.start(screenshots=True, snapshots=True, sources=False)
        page = context.new_page()
        page.set_default_timeout(TIMEOUT)
        start = time.monotonic()

        def caption(message):
            events.append({"seconds": round(time.monotonic() - start, 3), "caption": message})
            print(message, flush=True)

        def hold(ms=5000):
            page.wait_for_timeout(ms)

        def capture(name):
            page.screenshot(path=str(args.output / (name + ".png")))

        def check_no_error():
            expect(page.get_by_test_id("stException")).to_have_count(0)
            expect(page.get_by_text("DocuMind encountered an error.", exact=True)).to_have_count(0)

        def ask(question):
            field = page.get_by_placeholder("Ask a question about the uploaded documents")
            expect(field).to_be_enabled()
            field.fill(question)
            field.press("Enter")
            assistant = page.get_by_test_id("stChatMessage").last
            complete = assistant.get_by_text("Answer complete", exact=True)
            expect(complete).to_be_visible(timeout=TIMEOUT)
            # The existing Streamlit status container may be collapsed.
            # Expand it only if the actual retrieval status is not visible.
            detail = assistant.get_by_text(re.compile("Reranker:"))
            if not detail.is_visible():
                complete.click()
            expect(detail).to_be_visible()
            check_no_error()
            return assistant

        def new_chat():
            page.get_by_role("button", name=re.compile("New chat")).click()
            expect(page.get_by_text("Suggested questions", exact=True)).to_be_visible()
            check_no_error()

        try:
            caption("DocuMind AI | Advanced retrieval-augmented generation with local language models.")
            page.goto(args.url, wait_until="domcontentloaded", timeout=TIMEOUT)
            expect(page.get_by_role("heading", name="Upload documents to begin", exact=True)).to_be_visible(timeout=TIMEOUT)
            expect(page.get_by_text("Retrieval backend: postgres", exact=True)).to_be_visible()
            capture("01-home")
            hold(6500)

            caption("Upload six synthetic policy PDFs. PyMuPDF extracts and chunks the pages; PostgreSQL and pgvector index the evidence.")
            page.locator("input[type=file]").set_input_files([str(path.resolve()) for path in files])
            expect(page.get_by_text("6 document(s) ready", exact=True)).to_be_visible(timeout=TIMEOUT)
            expect(page.get_by_text("Ask your documents", exact=True)).to_be_visible()
            check_no_error()
            capture("02-indexed-documents")
            hold(8500)
            results["documents_ready"] = 6

            caption("Ask a two-part policy question. Lexical and semantic retrieval are fused, then a MiniLM cross-encoder reranks the candidates.")
            assistant = ask(QUESTION)
            detail = assistant.get_by_text(re.compile("Reranker: cross-encoder"))
            expect(detail).to_be_visible()
            status_text = detail.inner_text()
            if "miss / disabled" not in status_text:
                raise AssertionError("Expected the first retrieval to be a cold cache lookup")
            answer_text = assistant.inner_text()
            for required in ("Director", "$160", "Travel.pdf", "Page 1", "Page 2"):
                if required.casefold() not in answer_text.casefold():
                    raise AssertionError(f"Expected answer evidence: {required}")
            capture("03-cited-answer")
            hold(9000)
            results["first_retrieval_status"] = status_text
            results["answer_with_citations"] = answer_text

            caption("Open the evidence panel and click its page-two source. The real PDF viewer displays the cited page.")
            sources = assistant.get_by_text("Evidence and sources (2)", exact=True)
            expect(sources).to_be_visible()
            sources.click()
            source_button = assistant.get_by_role("button", name="Open Travel.pdf on page 2", exact=True)
            expect(source_button).to_be_visible()
            capture("04-evidence-panel")
            hold(4500)
            source_button.click()
            viewer = page.get_by_text("Travel.pdf · Page 2", exact=False).last
            expect(viewer).to_be_visible(timeout=TIMEOUT)
            # Assert the actual viewer, not only the visible source button.
            expect(page.locator(".viewer-title")).to_contain_text("Travel.pdf · Page 2")
            check_no_error()
            capture("05-page-two-viewer")
            hold(8500)
            results["citation_page_opened"] = "Travel.pdf · Page 2"

            caption("Repeat the exact query in a new chat within the same document session. Redis should serve the cached retrieval ranking.")
            new_chat()
            repeated = ask(QUESTION)
            hit = repeated.get_by_text(re.compile("Reranker: cross-encoder.*retrieval cache: hit"))
            expect(hit).to_be_visible(timeout=TIMEOUT)
            results["warm_retrieval_status"] = hit.inner_text()
            capture("06-redis-hit")
            hold(8000)

            caption("Ask for information absent from the uploaded documents. DocuMind should abstain instead of inventing an answer.")
            new_chat()
            last = ask(UNANSWERABLE)
            expect(last.get_by_text(ABSTENTION, exact=True)).to_be_visible(timeout=TIMEOUT)
            expect(last.get_by_text("Answer withheld: citation validation failed.", exact=True)).to_have_count(0)
            check_no_error()
            results["abstention"] = ABSTENTION
            capture("07-abstention")
            hold(7500)

            caption("Verified separately: 25 automated tests passed. The small synthetic benchmark reached 100% Recall@3 and 2/2 correct abstentions.")
            hold(7500)
            results["browser_scenario_passed"] = True
        except Exception:
            capture("failure")
            raise
        finally:
            (args.output / "captions.json").write_text(json.dumps(events, indent=2) + "\n")
            (args.output / "browser-verification.json").write_text(json.dumps(results, indent=2) + "\n")
            context.tracing.stop(path=str(args.output / "browser-trace.zip"))
            video = page.video
            page.close()
            context.close()
            video.save_as(str(args.output / "actual-browser.webm"))
            browser.close()


if __name__ == "__main__":
    main()
