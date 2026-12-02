// Tiny native launcher for BiletScan: starts the bundled Python running app.py
// from the launcher's own folder, then exits. Built as a GUI exe so it carries
// the custom icon; Python opens its own console window with the server log.
using System;
using System.Diagnostics;
using System.IO;

class Launcher
{
    static void Main()
    {
        string dir = AppDomain.CurrentDomain.BaseDirectory;
        var psi = new ProcessStartInfo
        {
            FileName = Path.Combine(dir, "python", "python.exe"),
            Arguments = "\"" + Path.Combine(dir, "app.py") + "\"",
            WorkingDirectory = dir,
            UseShellExecute = false
        };
        try { Process.Start(psi); }
        catch { /* fall back to BiletScan.bat */ }
    }
}
