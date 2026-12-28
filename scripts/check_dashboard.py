"""Run a browser smoke test against a locally built dashboard (requires Playwright)."""

import argparse
import base64
import json
import re
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

from navresilient.app import make_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chrome', help='Path to an existing Chrome or Edge executable')
    parser.add_argument('--report', type=Path, default=Path('figures/verified/metrics_S-Vw12.json'))
    parser.add_argument('--screenshot', type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding='utf-8'))
    tile = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+nmX0AAAAASUVORK5CYII=')
    with make_server(0, report=report) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path=args.chrome, headless=True)
                page = browser.new_page(viewport={'width': 1550, 'height': 1000})
                errors, zooms = [], []
                page.on('pageerror', lambda error: errors.append(str(error)))

                def local_tile(route):
                    z = re.search(r'/hot/(\d+)/', route.request.url)
                    if z:
                        zooms.append(int(z.group(1)))
                    route.fulfill(status=200, content_type='image/png', body=tile)

                page.route('https://**/hot/**', local_tile)
                page.route('https://fonts.**/**', lambda route: route.abort())
                page.goto(f'http://127.0.0.1:{server.server_port}', wait_until='domcontentloaded')
                maps = page.locator('.leaflet-container')
                maps.nth(1).wait_for()
                page.locator('.leaflet-control-attribution a', has_text='OpenStreetMap').last.wait_for(state='visible')
                page.wait_for_timeout(450)
                initial_zoom = zooms[-1]
                maps.nth(1).hover()
                for _ in range(3):
                    page.mouse.wheel(0, 360)
                    page.wait_for_timeout(250)
                page.wait_for_timeout(550)
                assert zooms[-1] < initial_zoom, (initial_zoom, zooms[-1])
                count = len(zooms)
                page.wait_for_timeout(1200)
                assert len(zooms) == count, 'Playback changed the viewport after manual zoom'
                page.get_by_role('button', name='Engine Benchmark').click()
                page.get_by_role('heading', name=re.compile(r'Engine benchmark.*' + re.escape(report['drive']))).wait_for()
                display = page.get_by_role('row', name=re.compile('Full engine'))
                result = report['results']['Full engine']
                display.get_by_text(f"{result['final_error_m']:.2f}", exact=True).first.wait_for()
                page.set_viewport_size({'width': 390, 'height': 844})
                assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth + 1')
                assert not errors, errors
                if args.screenshot:
                    page.screenshot(path=args.screenshot, full_page=True)
                print(f'Browser verified zoom {initial_zoom} to {zooms[-1]}, attribution and benchmark figures')
                browser.close()
        finally:
            server.shutdown()
            thread.join()


if __name__ == '__main__':
    main()
