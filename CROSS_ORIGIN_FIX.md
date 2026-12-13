# Google Colab cross-origin request fix

## Cause
The previous middleware compared the browser's public Colab proxy hostname
against `request.url.netloc`, which can be the internal Uvicorn host/port.
That comparison incorrectly rejected legitimate same-origin browser requests.

## Correction
`app.py` now:
- accepts browser requests marked `Sec-Fetch-Site: same-origin`;
- rejects requests marked `Sec-Fetch-Site: cross-site`;
- for requests without a same-origin Fetch Metadata header, checks the Origin
  host against forwarded-host, Host, and ASGI URL host;
- does not enable wildcard CORS.

## Apply
Upload this complete ZIP through the repository's existing ZIP replacement
workflow, then restart Uvicorn in Colab and hard-refresh the proxy page.

## Test
Run `python -m pytest -q`. Two regression tests cover legitimate same-origin
requests through a reverse proxy and rejection of cross-site requests.
