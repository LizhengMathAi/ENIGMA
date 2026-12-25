package org.enigma.pixel;

import android.app.Application;
import android.os.*;
import android.content.*;
import android.net.Uri;
import android.system.*;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.zip.*;
import org.json.*;

/** Keep work independent of Activity recreation. Only completed runs replace the export. */
public final class Session extends Application {
    Model model;
    File result;
    volatile JSONObject latest;
    volatile boolean busy, cancel, preparing;
    volatile String title = "", detail = "", note = "";
    volatile double fraction;
    volatile int revision;
    private final ExecutorService tasks = Executors.newSingleThreadExecutor();

    @Override
    public void onCreate() {
        super.onCreate();
        if (!getProcessName().equals(getPackageName()))
            return;
        try {
            model = new Model(this);
            result = new File(getNoBackupFilesDir(), "result.zip");
            if (result.exists())
                try (ZipFile file = new ZipFile(result)) {
                    latest =
                        new JSONObject(Model.read(file.getInputStream(file.getEntry("summary.json"))));
                }
        } catch (Exception e) {
            note = "Could not open local files. Check available storage.";
        }
    }

    void progress(String text, String sub, double percent) {
        title = text;
        detail = sub;
        fraction = percent;
    }
    interface Action {
        void run() throws Exception;
    }
    void start(boolean setup, String label, Action action) {
        if (busy)
            return;
        busy = true;
        preparing = setup;
        cancel = false;
        note = "";
        progress(label, "Starting…", 0);
        revision++;
        tasks.execute(() -> {
            try {
                action.run();
            } catch (Exception e) {
                if (cancel)
                    note = preparing ? "Setup paused. Verified files were kept."
                                     : "Run stopped. Your last export is unchanged.";
                else if (e instanceof IOException && e.getMessage() != null
                    && !e.getMessage().contains("/"))
                    note = e.getMessage();
                else
                    note = "Could not finish. Check free space and the selected files, then retry.";
            } finally {
                busy = false;
                revision++;
            }
        });
    }

    void prepare(List<Uri> selection) {
        start(true, selection == null ? "Downloading" : "Importing", () -> {
            if (selection == null)
                model.download();
            else
                model.load(selection);
        });
    }

    String[] last(String name) throws IOException {
        try (RandomAccessFile f = new RandomAccessFile(model.file(name), "r")) {
            f.seek(Math.max(0, f.length() - 512));
            String s, last = null;
            while ((s = f.readLine()) != null) last = s;
            return last == null ? new String[0] : last.split(",");
        }
    }

    JSONObject graph(boolean plain, Report report) throws Exception {
        report.clear();
        String name = plain ? "Baseline" : "ENIGMA";
        progress(name, "Loading training data…", 0);
        CountDownLatch done = new CountDownLatch(1);
        AtomicInteger code = new AtomicInteger(-9);
        ResultReceiver callback = new ResultReceiver(new Handler(getMainLooper())) {
            @Override
            protected void onReceiveResult(int result, Bundle data) {
                code.set(result);
                done.countDown();
            }
        };
        Intent cmd = new Intent(this, plain ? Worker.Baseline.class : Worker.Trim.class);
        cmd.putExtra("reply", callback).putExtra("dir", model.dir.getAbsolutePath());
        ServiceConnection conn = new ServiceConnection() {
            public void onServiceConnected(ComponentName n, IBinder binder) {}
            public void onServiceDisconnected(ComponentName n) {
                done.countDown();
            }
            public void onBindingDied(ComponentName n) {
                done.countDown();
            }
            public void onNullBinding(ComponentName n) {
                done.countDown();
            }
        };
        long start = SystemClock.elapsedRealtime();
        int peak = 0;
        Report.require(bindService(cmd, conn, BIND_AUTO_CREATE), "Cannot start trainer.");
        try {
            while (!done.await(500, TimeUnit.MILLISECONDS)) {
                if (cancel)
                    throw new InterruptedIOException();
                try {
                    String[] u = last("usage.csv");
                    int pss = Integer.parseInt(u[3]);
                    if (pss > 0)
                        peak = Math.max(peak, pss + (int) Debug.getPss());
                } catch (IOException | NumberFormatException | IndexOutOfBoundsException ignored) {
                }
                try {
                    String[] fields = last("trace.csv");
                    int step = Integer.parseInt(fields[0]), phase = Integer.parseInt(fields[1]),
                        i = Integer.parseInt(fields[2]);
                    int n = phase == 0 ? i + 1 : phase == 1 ? 37 : 73 - i;
                    long sec = (SystemClock.elapsedRealtime() - start) / 1000;
                    progress(name + "  ·  Step " + (step + 1) + " of 2",
                        (phase == 0          ? "Forward"
                                : phase == 1 ? "Loss"
                                             : "Backward")
                            + "  ·  "
                            + String.format(Locale.US, "%d:%02d elapsed", sec / 60, sec % 60),
                        Math.min(1., (step * 73 + n) / 146.));
                } catch (IOException | NumberFormatException | IndexOutOfBoundsException ignored) {
                }
            }
        } finally {
            unbindService(conn);
        }
        Report.require(
            code.get() == 0, name + " stopped (code " + code.get() + "). Check memory and retry.");
        progress("Checking " + name, "Hashing both training states…", 1);
        return report.collect(peak);
    }

    void train(boolean compare) {
        start(false, "Preparing run", () -> {
            Report.require(
                Os.sysconf(OsConstants._SC_PAGESIZE) == 4096, "This release needs 4 KiB memory pages.");
            Report.require(model.ready(), "Complete setup first.");
            model.space(0);
            Report r = new Report(model);
            File tmp = new File(getNoBackupFilesDir(), "new.zip");
            JSONObject summary = new JSONObject()
                                     .put("model", model.manifest.getString("repo"))
                                     .put("revision", model.manifest.getString("revision"))
                                     .put("version", "1.0")
                                     .put("device", Build.MODEL)
                                     .put("api", Build.VERSION.SDK_INT)
                                     .put("abi", Build.SUPPORTED_ABIS[0])
                                     .put("started_ms", System.currentTimeMillis());
            try {
                try (ZipOutputStream out =
                         new ZipOutputStream(new BufferedOutputStream(new FileOutputStream(tmp)))) {
                    out.setLevel(1);
                    if (compare) {
                        summary.put("plain", graph(true, r));
                        r.logs(out, "plain");
                    }
                    if (cancel)
                        throw new InterruptedIOException();
                    JSONObject fast = graph(false, r);
                    summary.put("trim", fast);
                    r.logs(out, "trim");
                    boolean ok = true;
                    if (compare) {
                        JSONObject checks = Report.compare(summary.getJSONObject("plain"), fast);
                        summary.put("strict_comparison", checks);
                        ok = checks.getBoolean("matched");
                    }
                    progress(
                        "Saving results", ok ? "Preparing your adapter…" : "Saving diagnostics…", 1);
                    if (ok)
                        r.adapter(out, summary);
                    Report.entry(out, "summary.json", summary.toString(2));
                }
                if (cancel)
                    throw new InterruptedIOException();
                Os.rename(tmp.getPath(), result.getPath());
                latest = summary;
                r.clear();
            } finally {
                tmp.delete();
            }
        });
    }

    void export(Uri destination) {
        start(false, "Exporting", () -> {
            try (InputStream in = new FileInputStream(result);
                 OutputStream out = getContentResolver().openOutputStream(destination, "wt")) {
                Report.require(out != null, "Choose a writable folder.");
                long sent = 0;
                int n;
                while ((n = in.read(model.buf)) != -1) {
                    out.write(model.buf, 0, n);
                    sent += n;
                    progress("Exporting", "Writing ZIP…", sent / (double) result.length());
                }
            }
            note = "Export complete. Open the ZIP in your chosen folder.";
        });
    }
}
