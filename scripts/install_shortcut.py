"""Put an LSLM icon on the desktop (macOS, Windows, Linux). Clicking it starts LSLM and opens it in the browser.

    uv run python scripts/install_shortcut.py              # install for this computer
    uv run python scripts/install_shortcut.py --remove     # take it away again

Run it again after moving the LSLM folder: the icon remembers where the folder is.
  macOS   ~/Desktop/LSLM.app  (also shows in the Dock while running; Quit there stops LSLM)
  Windows Desktop\\LSLM.lnk and Start menu\\LSLM.lnk  (a minimised console window runs LSLM)
  Linux   ~/Desktop/lslm.desktop and ~/.local/share/applications/lslm.desktop
Everywhere, the page's "Quit LSLM" button stops it, and a second click only reopens the page.
"""
import argparse
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
NAME = "LSLM"


def find_uv():
    uv = shutil.which("uv")
    if not uv:
        home = os.path.expanduser("~")
        for p in (os.path.join(home, ".local", "bin", "uv"), os.path.join(home, ".cargo", "bin", "uv"),
                  os.path.join(home, ".local", "bin", "uv.exe")):
            if os.path.isfile(p):
                uv = p
                break
    if not uv:
        sys.exit("uv not found. Install it first: https://docs.astral.sh/uv/")
    return os.path.abspath(uv)


def desktop_dir():
    system = platform.system()
    if system == "Windows":
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
                             capture_output=True, text=True)
        if out.stdout.strip():
            return out.stdout.strip()  # may be inside OneDrive
    if system == "Linux" and shutil.which("xdg-user-dir"):
        out = subprocess.run(["xdg-user-dir", "DESKTOP"], capture_output=True, text=True).stdout.strip()
        if out and out != os.path.expanduser("~"):
            return out
    return os.path.join(os.path.expanduser("~"), "Desktop")


# ------------------------------------------------------------------------------------------- macOS
# A small AppleScript app: it starts run.py in the background, stays in the Dock while LSLM runs,
# stops LSLM when quit from the Dock, and quits by itself when the page's Quit button is used.
APPLESCRIPT = r'''
property projectDir : "{root}"
property uvPath : "{uv}"
property appURL : "{url}"
property seenUp : false
property waited : 0

on isUp()
	try
		do shell script "curl -s -m 2 -o /dev/null -w '%{{http_code}}' " & appURL & "/api/status | grep -q 200"
		return true
	on error
		return false
	end try
end isUp

on run
	set seenUp to false
	set waited to 0
	-- run.py opens the browser when the model is ready (or at once, if LSLM is already running)
	do shell script "cd " & quoted form of projectDir & " && nohup " & quoted form of uvPath & " run python run.py > lslm.log 2>&1 &"
end run

on reopen
	-- clicking the icon (or the Dock icon) again: show the page
	if isUp() then open location appURL
end reopen

on idle
	if isUp() then
		set seenUp to true
	else if seenUp then
		quit -- stopped from the page's Quit button
	else
		set waited to waited + 3
		if waited > 300 then
			display dialog "LSLM did not start. Details are in lslm.log in the LSLM folder." buttons {{"OK"}} default button 1 with icon caution
			quit
		end if
	end if
	return 3
end idle

on quit
	try
		do shell script "curl -s -m 5 -X POST -H 'Content-Type: application/json' -d '{{}}' " & appURL & "/api/quit"
	end try
	continue quit
end quit
'''


def app_url():
    sys.path.insert(0, ROOT)
    from run import load_config  # noqa: E402
    return f"http://127.0.0.1:{load_config(os.path.join(ROOT, 'config.json'))['app_port']}"


def install_mac(uv, dest_dir):
    app = os.path.join(dest_dir, f"{NAME}.app")
    if os.path.exists(app):
        shutil.rmtree(app)
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "lslm.applescript")
        script = APPLESCRIPT.format(root=ROOT.replace('"', '\\"'), uv=uv.replace('"', '\\"'), url=app_url())
        open(src, "w", encoding="utf-8").write(script)
        subprocess.run(["osacompile", "-s", "-o", app, src], check=True)  # -s: stay open (Dock icon)
    res = os.path.join(app, "Contents", "Resources")
    shutil.copy(os.path.join(ASSETS, "lslm.icns"), os.path.join(res, "applet.icns"))
    for extra in ("Assets.car",):  # newer macOS prefers this compiled icon over applet.icns
        p = os.path.join(res, extra)
        if os.path.exists(p):
            os.remove(p)
    plist_path = os.path.join(app, "Contents", "Info.plist")
    with open(plist_path, "rb") as f:
        info = plistlib.load(f)
    info.pop("CFBundleIconName", None)
    info.update({"CFBundleName": NAME, "CFBundleDisplayName": NAME, "CFBundleIdentifier": "local.lslm.launcher",
                 "CFBundleIconFile": "applet"})
    with open(plist_path, "wb") as f:
        plistlib.dump(info, f)
    subprocess.run(["codesign", "--force", "--deep", "--sign", "-", app], check=True, capture_output=True)
    subprocess.run(["touch", app])  # make Finder pick up the new icon
    return [app]


# ------------------------------------------------------------------------------------------- Windows
def install_windows(uv, dest_dir):
    start_menu = os.path.join(os.environ.get("APPDATA", ""), "Microsoft", "Windows", "Start Menu", "Programs")
    links = [os.path.join(dest_dir, f"{NAME}.lnk")] + ([os.path.join(start_menu, f"{NAME}.lnk")]
                                                       if os.path.isdir(start_menu) else [])
    for link in links:
        ps = (
            "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:LSLM_LINK); "
            "$s.TargetPath = $env:LSLM_UV; $s.Arguments = 'run python run.py'; "
            "$s.WorkingDirectory = $env:LSLM_ROOT; $s.IconLocation = $env:LSLM_ICON + ',0'; "
            "$s.WindowStyle = 7; $s.Description = 'Start LSLM'; $s.Save()"
        )  # paths go through environment variables, so quotes or spaces in them cannot break the command
        env = dict(os.environ, LSLM_LINK=link, LSLM_UV=uv, LSLM_ROOT=ROOT,
                   LSLM_ICON=os.path.join(ASSETS, "lslm.ico"))
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                       check=True, env=env)
    return links


# ------------------------------------------------------------------------------------------- Linux
def desktop_entry(uv):
    def q(s):  # quoting rules of the Desktop Entry spec for Exec
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`").replace("$", "\\$") + '"'
    return "\n".join([
        "[Desktop Entry]", "Type=Application", f"Name={NAME}",
        "Comment=A small model that looks facts up instead of remembering them",
        f"Exec={q(uv)} run --project {q(ROOT)} python {q(os.path.join(ROOT, 'run.py'))}",
        f"Path={ROOT}", f"Icon={os.path.join(ASSETS, 'lslm.png')}", "Terminal=false",
        "Categories=Education;Utility;", "StartupNotify=false", ""])


def install_linux(uv, dest_dir):
    apps = os.path.join(os.path.expanduser("~"), ".local", "share", "applications")
    os.makedirs(apps, exist_ok=True)
    files = [os.path.join(apps, "lslm.desktop")]
    if os.path.isdir(dest_dir):
        files.append(os.path.join(dest_dir, "lslm.desktop"))
    for path in files:
        with open(path, "w", encoding="utf-8") as f:
            f.write(desktop_entry(uv))
        os.chmod(path, 0o755)
        if shutil.which("gio"):  # GNOME: mark as trusted so it starts without an "untrusted" prompt
            subprocess.run(["gio", "set", path, "metadata::trusted", "true"], capture_output=True)
    if shutil.which("update-desktop-database"):
        subprocess.run(["update-desktop-database", apps], capture_output=True)
    return files


def remove(system, dest_dir):
    targets = {
        "Darwin": [os.path.join(dest_dir, f"{NAME}.app")],
        "Windows": [os.path.join(dest_dir, f"{NAME}.lnk"),
                    os.path.join(os.environ.get("APPDATA", ""), "Microsoft", "Windows", "Start Menu", "Programs",
                                 f"{NAME}.lnk")],
        "Linux": [os.path.join(dest_dir, "lslm.desktop"),
                  os.path.join(os.path.expanduser("~"), ".local", "share", "applications", "lslm.desktop")],
    }[system]
    for t in targets:
        if os.path.isdir(t):
            shutil.rmtree(t)
            print("removed", t)
        elif os.path.exists(t):
            os.remove(t)
            print("removed", t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remove", action="store_true", help="remove the shortcut")
    ap.add_argument("--dest", help="folder for the icon (default: your desktop)")
    args = ap.parse_args()
    system = platform.system()
    if system not in ("Darwin", "Windows", "Linux"):
        sys.exit(f"unsupported system: {system}")
    dest = args.dest or desktop_dir()
    if args.remove:
        return remove(system, dest)
    uv = find_uv()
    made = {"Darwin": install_mac, "Windows": install_windows, "Linux": install_linux}[system](uv, dest)
    for m in made:
        print("created", m)
    print("Double-click the LSLM icon to start it.")


if __name__ == "__main__":
    main()
