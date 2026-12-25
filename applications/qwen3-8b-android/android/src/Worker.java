package org.enigma.pixel;

import android.app.Service;
import android.content.Intent;
import android.os.Binder;
import android.os.IBinder;
import android.os.Process;
import android.os.ResultReceiver;

/** Per-graph process. No model, heap or optimizer globals are reused by a second run. */
public abstract class Worker extends Service {
    public static final class Baseline extends Worker {}
    public static final class Trim extends Worker {}
    private static native int execute(String workingDirectory);

    @Override
    public IBinder onBind(Intent intent) {
        ResultReceiver reply = intent.getParcelableExtra("reply");
        new Thread(() -> {
            try {
                System.loadLibrary(this instanceof Baseline ? "plain" : "trim");
                int code = execute(intent.getStringExtra("dir"));
                reply.send(code, null);
            } catch (Throwable t) {
                android.util.Log.e("Enigma", "Worker failed", t);
                reply.send(-4, null);
            }
        }, "native-update").start();
        return new Binder();
    }
    @Override
    public void onDestroy() {
        super.onDestroy();
        // This service never lives in the UI process. Release all graph memory on unbind.
        Process.killProcess(Process.myPid());
    }
}
