"""Explicit Playwright test entrypoint; uses only mocked scoring + synthetic upload."""
from threading import Thread
from werkzeug.serving import make_server
from backend_server import create_app
from test_detector import png

def main():
    from playwright.sync_api import sync_playwright
    server=make_server("127.0.0.1",0,create_app(lambda data:-.25))
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(headless=True)
            page=browser.new_page(accept_downloads=True)
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.locator("#file").set_input_files({"name":"synthetic.png","mimeType":"image/png","buffer":png()})
            page.locator("#analyze").click()
            page.locator("#results").wait_for(state="visible")
            assert page.locator("#verdict").inner_text()=="Statistical outlier"
            assert page.locator("#score").inner_text()=="-0.25000"
            with page.expect_download() as event:
                page.locator("#download").click()
            assert event.value.suggested_filename=="verity-report.json"
            browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)

if __name__=="__main__":
    main()
