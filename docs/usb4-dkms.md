# USB4 stream modules on a distribution kernel

For host USB4 on a distribution that already provides `thunderbolt_stream`, use
`scripts/pair/ds41-pair driver`. See the [kernel support table](pair.md#usb4-kernel-support).

The DKMS recipe replaces `thunderbolt`, `thunderbolt_stream` and `thunderbolt_net` together. The
stream driver uses extensions in the patched core, so all three are built in one Kbuild invocation
against the distribution kernel's configuration and symbol table. The source pin is the same as
for the [patched-kernel route](pair-setup.md#driver-and-driver-verify). This recipe was checked at
the script level. Kernel ABI compatibility and GPU-direct operation require qualification on the
target distribution and kernel.

## Install on each node

Install DKMS, Git, the kernel build toolchain and the headers for the running kernel. For example,
on Arch with the `linux` package, install `dkms`, `git`, `base-devel` and `linux-headers`. Use the
matching headers package for other flavors. The headers must include `Module.symvers`.
The kernel must provide modular USB4 and USB4 configfs support, configfs and DMA-BUF. The build
checks the distribution's module dependency index, when present, for other modules that would
still expect the stock USB4 core ABI.

From the engine checkout, after `ds41-pair init`:

```sh
scripts/pair/ds41-pair driver --dkms --yes-root
```

Omit `--yes-root` to print the root commands for review. The first run fetches and applies the
pinned series, stages the driver sources and the recipe under `DEPS_DIR/usb4-modules/<kernel>/`,
then uses `dkms install` on that local source directory. DKMS keeps the package in its source
tree and can rebuild it for later kernels through the distribution's DKMS hook, with matching
headers installed. A build or symbol check failure means that kernel needs a compatible driver
source update. Keep a working kernel entry for upgrades.

If Secure Boot is enabled, enroll the key used by your distribution's DKMS signing setup.
If the initramfs contains any of the three USB4 modules, regenerate it with your distribution's
tool after installation (for example `mkinitcpio -P` on an Arch installation using mkinitcpio).
Reboot so the replacement module set loads together, then verify on both nodes.

```sh
dkms status strix-usb4/0.1.0 -k "$(uname -r)"
modinfo -n thunderbolt_stream
scripts/pair/ds41-pair driver-verify
scripts/pair/ds41-pair check
```

The first two commands identify the installed module set. Check the live stream attributes
after reboot. The setup service creates host streams by default. To use GPU-direct, configure
matching data channels on both nodes as described in the
[USB4 transport guide](architecture/16-direct-gpu-transport.md) and keep host control channels.

## Remove the DKMS module set

```sh
sudo dkms remove strix-usb4/0.1.0 --all
```

If you are returning to stock host streams, keep the pair service and its udev rule. If you are
returning to normal USB4 networking, disable `usb4stream-pair.service` and remove the pair kit's
`/etc/modprobe.d/strix-usb4.conf`. Refresh the initramfs if it includes USB4 modules and reboot.
