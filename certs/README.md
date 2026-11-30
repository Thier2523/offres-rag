# Extra root certificates (optional)

If your network or antivirus inspects HTTPS (Avast, Kaspersky, company proxy…), downloads fail inside Docker
with `CERTIFICATE_VERIFY_FAILED`. Export that root certificate in PEM format into this folder as `*.crt`:
the image trusts it at build time (pip) and at run time (Box sync, cloud APIs).

`*.crt` files are machine-specific and ignored by Git.
