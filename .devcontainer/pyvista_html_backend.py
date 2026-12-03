"""Show PyVista's "html" notebook backend as a plain HTML iframe instead of a widget.

Copied into ~/.ipython/profile_default/startup/ by .devcontainer/on-create.sh, so it runs in
every kernel of a codespace.

Why: with trame-pyvista and anywidget installed (see environment.yml), the "html" backend
returns an anywidget. VS Code's notebook widget renderer fails on it with "Cannot read
properties of undefined (reading 'ipywidgetsKernel')", so plots in a codespace show only that
error. The same self-contained scene displayed as text/html needs no widget machinery and
renders in VS Code. The published book and JupyterLab keep trame-pyvista's widget; this file
is installed only in the devcontainer.

Notebooks need no change: they keep calling pyvista.set_jupyter_backend("html") and
plotter.show().
"""


def _register_plain_html_backend():
    try:
        import pyvista
        # Import first: trame-pyvista registers its own "html" handler with override=True at
        # import time, which would replace ours if it were imported later. Once ours is in
        # the registry, pyvista's entry-point scan skips the name.
        import trame_pyvista  # noqa: F401
    except ImportError:
        return

    import html

    from IPython.display import HTML

    def show_plain_html(plotter, screenshot=None, **kwargs):
        page = plotter.trame.export_html(None).getvalue()
        width = kwargs.get("width", "100%")
        height = kwargs.get("height", "600px")
        # Wrapped in a <div>: IPython warns "Consider using IPython.display.IFrame" for HTML
        # that starts with <iframe, and IFrame cannot take inline (srcdoc) content.
        return HTML(
            f'<div><iframe srcdoc="{html.escape(page, quote=True)}" '
            f'style="width: {width}; height: {height}; border: none;"></iframe></div>'
        )

    pyvista.register_jupyter_backend("html", show_plain_html, override=True)


_register_plain_html_backend()
del _register_plain_html_backend
