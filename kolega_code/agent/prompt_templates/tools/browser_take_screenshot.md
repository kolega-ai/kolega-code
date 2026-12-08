Capture a visual screenshot of the page or one element.

Use browser_snapshot, not the screenshot, to choose interaction targets.

Args:
    target: Optional snapshot ref or unique selector.
    image_type: png or jpeg.
    full_page: Capture the full scrollable page.
    scale: css or device pixel scale.
    filename: Optional project-relative or absolute path to also save the screenshot. Prefer a path outside the project, such as /tmp/screenshots/home-1440.png, so screenshots are not committed with the project. Extension must match image_type.
