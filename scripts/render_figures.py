#!/usr/bin/env python3
"""
A utility script to render HTML architecture diagrams to PNG images.

This script uses Playwright to launch a headless browser, take a screenshot
of the specified HTML element, and save it as a high-quality PNG. It is
designed to produce images with exact dimensions based on the content, which
is ideal for academic papers.
"""
import os
import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright

def render_html_to_png(html_path: Path, output_path: Path, selector: str):
    """Renders a specific element from an HTML file to a PNG image."""
    print(f"Processing '{html_path.name}'...")
    
    if not html_path.exists():
        print(f"  - Error: Input file not found at '{html_path}'")
        return

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            
            # Use file:// protocol for local files
            page.goto(html_path.as_uri())
            
            element = page.query_selector(selector)
            if not element:
                print(f"  - Error: Could not find element with selector '{selector}'")
                browser.close()
                return

            print(f"  - Taking screenshot of '{selector}'...")
            element.screenshot(path=output_path)
            
            browser.close()
            print(f"  - Successfully saved to '{output_path}'")

    except Exception as e:
        print(f"  - An error occurred: {e}")
        print("  - Please ensure Playwright is installed correctly (`pip install playwright` and `playwright install`)")

def main():
    """Finds all architecture diagrams and renders them."""
    parser = argparse.ArgumentParser(description="Render HTML architecture diagrams to PNG files.")
    parser.add_argument(
        '--docs_dir', type=str, default='docs',
        help='Directory containing the HTML source files (relative to project root).'
    )
    parser.add_argument(
        '--output_dir', type=str, default='results/figures',
        help='Directory to save the rendered PNG files (relative to project root).'
    )
    parser.add_argument(
        '--selector', type=str, default='.architecture-container',
        help='CSS selector of the element to screenshot.'
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    docs_path = project_root / args.docs_dir
    output_path = project_root / args.output_dir

    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Output directory is '{output_path}'")

    html_files = sorted(docs_path.glob("stage*.html"))
    if not html_files:
        print(f"No 'stage*.html' files found in '{docs_path}'.")
        return
        
    print(f"\nFound {len(html_files)} HTML files to render.")

    for html_file in html_files:
        output_file = output_path / f"{html_file.stem}.png"
        render_html_to_png(html_file, output_file, args.selector)

    print("\nRendering process complete.")

if __name__ == '__main__':
    main()
