# Offline bundle

Fill this folder before the event, on a machine with a network, and copy the whole folder to a USB stick or send it by AirDrop.
`setup.sh` looks here first. With the binary tarball in place, `setup.sh` and both steps need no network, because the chat model is trained from scratch and nothing else is fetched.

## Fill it

```bash
offline/fill.sh
```

It downloads what is missing, about 13 MB, and checks every file:

- The two binary tarballs for release 0.7.5 (Apple silicon Mac, Linux x86_64), each with its `.sha256`, checked with `shasum -a 256 -c`. The release has no Intel Mac file. The script tries it and skips it when it is not there.

Then it writes `offline/SHA256SUMS`. `DRY_RUN=1 offline/fill.sh` prints the downloads and fetches nothing. `offline/fill.sh --check` checks the files that are there.

The version comes from `FT_VERSION` in `setup.sh`. Keep the file names exactly as the script writes them: `setup.sh` refuses a tarball with no `.sha256` next to it.

## Check a copy

On any copy of the folder, with the network off:

```bash
cd offline && shasum -a 256 -c SHA256SUMS      # every line says OK
cd .. && ./setup.sh                            # ends with SETUP PASS and says "Using the offline copy"
```

## On the attendee's laptop

Copy the whole folder, with `offline/` inside it. AirDrop marks files it delivers.
`setup.sh` removes that mark from the tarball and the binary on a Mac.
If macOS still says the binary cannot be opened, run `xattr -dr com.apple.quarantine bin/` in the folder.

## Fill it by hand

If `fill.sh` cannot run, these are the same files:

```bash
V=0.7.5
B=https://github.com/puranikyashaswin/ferrotensor/releases/download/v$V
for T in ferrotensor-cli-v$V-aarch64-apple-darwin ferrotensor-cli-v$V-x86_64-unknown-linux-gnu; do
  curl -fLO $B/$T.tar.gz
  curl -fLO $B/$T.tar.gz.sha256
  shasum -a 256 -c $T.tar.gz.sha256
done
```
