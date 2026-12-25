package org.enigma.pixel;

import android.app.*;
import android.content.*;
import android.content.res.ColorStateList;
import android.graphics.*;
import android.graphics.drawable.*;
import android.net.Uri;
import android.os.*;
import android.view.*;
import android.widget.*;
import java.util.*;
import org.json.*;

public final class Home extends Activity {
    static final int BG = 0xfff4f6fb, INK = 0xff181933, SUB = 0xff616881, PURPLE = 0xff5144dc,
                     SOFT = 0xffedebff, WHITE = Color.WHITE, EDGE = 0xffe1e5ef, GREEN = 0xff087566;
    Session app;
    LinearLayout root, page;
    int tab, seen = -1;
    TextView live, sub, percent;
    ProgressBar bar;
    final Handler handler = new Handler(Looper.getMainLooper());
    final Runnable tick = new Runnable() {
        public void run() {
            if (seen != app.revision)
                render();
            if (app.busy && bar != null) {
                live.setText(app.title);
                sub.setText(app.detail);
                percent.setText(fmt("%.0f%%", 100 * app.fraction));
                bar.setProgress((int) (1000 * app.fraction));
            }
            handler.postDelayed(this, 350);
        }
    };

    static String fmt(String pattern, Object... args) {
        return String.format(Locale.US, pattern, args);
    }
    int dp(float n) {
        return Math.round(n * getResources().getDisplayMetrics().density);
    }
    LinearLayout.LayoutParams size(int w, int h) {
        return new LinearLayout.LayoutParams(w, h);
    }
    LinearLayout.LayoutParams flex() {
        return new LinearLayout.LayoutParams(0, -2, 1);
    }
    GradientDrawable box(int color, int radius) {
        GradientDrawable shape = new GradientDrawable();
        shape.setColor(color);
        shape.setCornerRadius(dp(radius));
        return shape;
    }
    void pad(View v, int x, int y) {
        v.setPadding(dp(x), dp(y), dp(x), dp(y));
    }
    void gap(LinearLayout parent, int h) {
        parent.addView(new Space(this), size(1, dp(h)));
    }
    LinearLayout column() {
        LinearLayout l = new LinearLayout(this);
        l.setOrientation(LinearLayout.VERTICAL);
        return l;
    }
    LinearLayout row() {
        LinearLayout l = new LinearLayout(this);
        l.setGravity(Gravity.CENTER_VERTICAL);
        return l;
    }
    TextView label(String s, int sp, int color, boolean bold) {
        TextView t = new TextView(this);
        t.setText(s);
        t.setTextSize(sp);
        t.setTextColor(color);
        t.setTypeface(Typeface.create(bold ? "sans-serif-medium" : "sans-serif", Typeface.NORMAL));
        t.setIncludeFontPadding(false);
        t.setLineSpacing(dp(2), 1);
        return t;
    }
    void line(LinearLayout l, String s, int sp, int color, boolean bold) {
        l.addView(label(s, sp, color, bold));
    }
    void clickable(View v, View.OnClickListener click) {
        v.setForeground(new RippleDrawable(ColorStateList.valueOf(0x254638cb), null, box(WHITE, 14)));
        v.setOnClickListener(click);
        v.setFocusable(true);
    }
    LinearLayout card() {
        LinearLayout l = column();
        GradientDrawable bg = box(WHITE, 20);
        bg.setStroke(dp(1), EDGE);
        l.setBackground(bg);
        pad(l, 19, 19);
        page.addView(l, size(-1, -2));
        return l;
    }
    void action(LinearLayout parent, String title, boolean primary, View.OnClickListener click) {
        TextView v = label(title, 16, primary ? WHITE : PURPLE, true);
        v.setGravity(Gravity.CENTER);
        v.setMinHeight(dp(52));
        pad(v, 8, 10);
        v.setBackground(box(primary ? PURPLE : SOFT, 15));
        clickable(v, click);
        gap(parent, 12);
        parent.addView(v, size(-1, -2));
    }
    void item(LinearLayout l, String key, String value) {
        LinearLayout r = row();
        r.addView(label(key, 14, SUB, false), flex());
        line(r, value, 14, INK, true);
        gap(l, 13);
        l.addView(r);
    }

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        app = (Session) getApplication();
        if (state != null)
            tab = state.getInt("tab");
        getWindow().setDecorFitsSystemWindows(false);
        root = column();
        root.setBackgroundColor(BG);
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            Insets b =
                insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
            v.setPadding(b.left, b.top, b.right, b.bottom);
            return insets;
        });
        setContentView(root);
    }
    @Override
    protected void onSaveInstanceState(Bundle state) {
        state.putInt("tab", tab);
        super.onSaveInstanceState(state);
    }
    @Override
    protected void onResume() {
        super.onResume();
        tick.run();
    }
    @Override
    protected void onPause() {
        handler.removeCallbacks(tick);
        super.onPause();
    }

    // A continuous family of curves drawn in device coordinates, independent of screen ratio.
    final class Ribbon extends View {
        Ribbon() {
            super(Home.this);
        }
        @Override
        protected void onDraw(Canvas c) {
            float w = getWidth(), h = getHeight();
            Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
            p.setStyle(Paint.Style.STROKE);
            p.setStrokeWidth(dp(1) * .85f);
            p.setShader(new LinearGradient(.48f * w, 0, w, -.04f * h,
                new int[] {0x005678ff, 0xff937afe, 0xff6ef4d7}, null, Shader.TileMode.CLAMP));
            Path path = new Path();
            for (int i = 0; i < 30; i++) {
                float a = i / 29f;
                path.reset();
                path.moveTo(.35f * w, h * (.03f + .06f * a));
                path.cubicTo(.56f * w, h * (.02f + 1.14f * a), .61f * w, h * (1.29f - .58f * a), .8f * w,
                    h * (.59f - .36f * a));
                path.cubicTo(.93f * w, h * (.08f - .27f * a), 1.03f * w, h * (.47f + .67f * a),
                    1.18f * w, h * .23f);
                c.drawPath(path, p);
            }
        }
    }
    void licenses() {
        try (java.io.InputStream code = getAssets().open("ENIGMA-LICENSE.txt");
             java.io.InputStream model = getAssets().open("QWEN-LICENSE.txt")) {
            String text = "ENIGMA\n\n" + Model.read(code)
                + "\n\nQwen3-8B · Qwen Team\nENIGMA stores the BF16 words in a lossless layout "
                + "with a row dictionary. The adapter is trained locally.\n\n" + Model.read(model);
            new AlertDialog.Builder(this).setTitle("Licenses").setMessage(text)
                .setPositiveButton("Close", null).show();
        } catch (java.io.IOException e) {
            Toast.makeText(this, "License text unavailable", Toast.LENGTH_SHORT).show();
        }
    }

    void header() {
        LinearLayout r = row();
        pad(r, 21, 17);
        ImageView logo = new ImageView(this);
        logo.setImageResource(R.drawable.icon);
        r.addView(logo, size(dp(34), dp(34)));
        TextView word = label("ENIGMA", 19, INK, true);
        word.setLetterSpacing(.09f);
        word.setPadding(dp(10), 0, 0, 0);
        r.addView(word, flex());
        TextView info = label("About  ⓘ", 14, SUB, true);
        info.setGravity(Gravity.CENTER);
        pad(info, 6, 8);
        clickable(info,
            v
            -> new AlertDialog.Builder(this)
                   .setTitle("ENIGMA  ·  1.0")
                   .setMessage(
                       "Run two fixed Qwen3-8B LoRA updates on this phone’s CPU. Each run starts from "
                       + "the same weights and examples.\n\nKeep this app open. Training needs no "
                       + "network access. Export your result before another run replaces it.\n\nClear "
                       + "app storage in Android Settings to remove the model and local results.")
                   .setNeutralButton("Licenses", (d, i) -> licenses())
                   .setPositiveButton("Got it", null)
                   .show());
        r.addView(info);
        root.addView(r);
    }
    void hero(boolean ready) {
        FrameLayout hero = new FrameLayout(this);
        GradientDrawable bg = new GradientDrawable(
            GradientDrawable.Orientation.BL_TR, new int[] {0xff12142d, 0xff252154, 0xff4738a1});
        bg.setCornerRadius(dp(24));
        hero.setBackground(bg);
        hero.setClipToOutline(true);
        hero.addView(new Ribbon(), new FrameLayout.LayoutParams(-1, -1));
        LinearLayout l = column();
        pad(l, 21, 22);
        TextView tag = label(ready ? "●  OFFLINE READY" : "●  ON-DEVICE TRAINING", 11, 0xff83f9dc, true);
        tag.setLetterSpacing(.09f);
        l.addView(tag);
        gap(l, 22);
        TextView name = label("Qwen3-8B", 32, WHITE, true);
        name.setLetterSpacing(-.035f);
        l.addView(name);
        gap(l, 6);
        line(l, "BF16   ·   LoRA rank 8   ·   2 steps", 14, 0xffd7d6ff, false);
        hero.addView(l);
        page.addView(hero, size(-1, -2));
        gap(page, 23);
    }
    void heading(String title) {
        line(page, title, 22, INK, true);
        gap(page, 12);
    }
    void setup() {
        Model m = app.model;
        heading("Set up your model");
        LinearLayout l = card();
        line(l, "Download once, then train offline.", 16, INK, true);
        gap(l, 8);
        line(l, "Use Wi-Fi or import an existing ENIGMA kit. Each file is verified before training.", 14,
            SUB, false);
        item(l, "Free storage", fmt("%.1f GiB", m.dir.getUsableSpace() / 1073741824.));
        item(l, "Space needed",
            fmt("%.1f GiB", ((m.total - m.verified() - m.partial()) + Model.RESERVE) / 1073741824.));
        gap(page, 7);
        action(page,
            (m.partial() + m.verified() > 0 ? "Resume" : "Download")
                + fmt("   ·   %.2f GiB", (m.total - m.verified() - m.partial()) / 1073741824.),
            true, v -> {
                app.prepare(null);
                render();
            });
        action(page, "Import ZIP or model files", false, v -> {
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT)
                           .addCategory(Intent.CATEGORY_OPENABLE)
                           .setType("*/*")
                           .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
            startActivityForResult(i, 1);
        });
    }

    void runPanel() {
        LinearLayout l = card(), top = row();
        live = label(app.title, 16, INK, true);
        percent = label("", 14, PURPLE, true);
        top.addView(live, flex());
        top.addView(percent);
        l.addView(top);
        gap(l, 14);
        bar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        bar.setMax(1000);
        bar.setProgressTintList(ColorStateList.valueOf(PURPLE));
        l.addView(bar, size(-1, dp(9)));
        gap(l, 10);
        sub = label(app.detail, 14, SUB, false);
        l.addView(sub);
        gap(page, 18);
        line(page, "Keep ENIGMA open. The screen will stay awake until this task finishes.", 14, SUB,
            false);
        if (!app.title.equals("Exporting"))
            action(page, app.preparing ? "Pause setup" : "Stop run", false, v -> {
                if (app.preparing) {
                    app.cancel = true;
                    return;
                }
                new AlertDialog.Builder(this)
                    .setTitle("Stop this run?")
                    .setMessage("The current updates will be discarded.")
                    .setNegativeButton("Continue", null)
                    .setPositiveButton("Stop", (d, i) -> app.cancel = true)
                    .show();
            });
    }

    String mem(JSONObject r) {
        return r.isNull("peak_pss_gib") ? "Unavailable" : fmt("%.3f GiB", r.optDouble("peak_pss_gib"));
    }
    String time(JSONObject r) {
        return fmt("%.1f s", r.optDouble("seconds"));
    }
    void pair(LinearLayout l, String name, String a, String b) {
        LinearLayout row = row();
        row.addView(label(name, 13, SUB, false), flex());
        for (String value : new String[] {a, b}) {
            TextView t = label(value, 13, row.getChildCount() == 2 ? PURPLE : INK, true);
            t.setGravity(Gravity.END);
            row.addView(t, flex());
        }
        gap(l, 13);
        l.addView(row);
    }
    void panel() {
        JSONObject last = app.latest, fast = last == null ? null : last.optJSONObject("trim");
        JSONObject proof = last == null ? null : last.optJSONObject("strict_comparison");
        boolean bench = tab == 1;
        heading(bench ? "Benchmark" : "Train");
        LinearLayout l = card();
        if (bench && proof != null) {
            JSONObject base = last.optJSONObject("plain");
            boolean ok = proof.optBoolean("matched");
            line(l, ok ? "Both states match exactly" : "State mismatch", 17, ok ? GREEN : 0xffa53927,
                true);
            pair(l, "Metric", "Baseline", "ENIGMA");
            for (int i = 0; i < 2; i++)
                pair(l, "Step " + (i + 1), time(base.optJSONArray("steps").optJSONObject(i)),
                    time(fast.optJSONArray("steps").optJSONObject(i)));
            pair(l, "Total", time(base), time(fast));
            pair(l, "Peak PSS", mem(base), mem(fast));
            item(l, "Speed ratio", fmt("%.2f×", proof.optDouble("speedup")));
            if (!base.isNull("peak_pss_gib") && !fast.isNull("peak_pss_gib"))
                item(l, "Peak PSS change",
                    fmt("%+.1f%%",
                        100 * (fast.optDouble("peak_pss_gib") / base.optDouble("peak_pss_gib") - 1)));
        } else if (!bench && fast != null) {
            boolean mismatch = proof != null && !proof.optBoolean("matched");
            line(l, mismatch ? "State mismatch" : "Two updates complete", 17,
                mismatch ? 0xffa53927 : GREEN, true);
            for (int i = 0; i < 2; i++)
                item(l, "Step " + (i + 1), time(fast.optJSONArray("steps").optJSONObject(i)));
            item(l, "Trainer peak PSS", mem(fast));
            item(l, "State comparison",
                proof == null                     ? "Not run"
                    : proof.optBoolean("matched") ? "Exact match"
                                                  : "Mismatch");
        } else {
            line(l, bench ? "Compare both training graphs" : "One local training run", 17, INK, true);
            gap(l, 8);
            line(l,
                bench ? "Runs the baseline, then ENIGMA. Checks both updated states byte for byte."
                      : "Update 21.8M adapter parameters on this phone using two fixed batches.",
                14, SUB, false);
            item(l, "Execution", bench ? "Baseline + ENIGMA" : "ENIGMA  ·  CPU");
            item(l, "Training tokens", bench ? "1,937 per graph" : "795 + 1,142");
            item(l, bench ? "Updates" : "Optimizer", bench ? "2 per graph" : "AdamW");
        }
        gap(page, 6);
        action(page,
            bench              ? "Run benchmark"
                : fast == null ? "Start training"
                               : "Train again",
            true, v -> {
                if (app.latest == null)
                    begin(bench);
                else
                    new AlertDialog.Builder(this)
                        .setTitle("Start a new run?")
                        .setMessage("A completed run replaces the last result. Export first if you want "
                                    + "to keep it.")
                        .setNegativeButton("Cancel", null)
                        .setPositiveButton("Start", (d, i) -> begin(bench))
                        .show();
            });
        if (fast != null)
            action(page, "View export", false, v -> {
                tab = 2;
                render();
            });
        else {
            gap(page, 14);
            line(page,
                bench ? "The baseline uses more memory. Close other apps before starting."
                      : "Keep the app open. You can export the adapter when training finishes.",
                14, SUB, false);
        }
    }
    void begin(boolean bench) {
        app.train(bench);
        render();
    }
    void exportPanel() {
        heading("Export");
        LinearLayout l = card();
        if (app.latest == null) {
            line(l, "No results yet", 17, INK, true);
            gap(l, 9);
            line(l, "Finish training or run a benchmark to save an adapter and a report.", 14, SUB,
                false);
            action(page, "Go to Train", true, v -> {
                tab = 0;
                render();
            });
            return;
        }
        boolean valid = app.latest.has("updated_factors_sha256");
        line(l, valid ? "Your adapter is ready" : "Diagnostics only", 17, valid ? GREEN : INK, true);
        gap(l, 8);
        line(l,
            valid ? "The ZIP includes your LoRA adapter, its PEFT configuration and the run report."
                  : "The two graphs disagreed. Export logs to inspect the difference.",
            14, SUB, false);
        item(l, "Latest run", app.latest.has("plain") ? "Benchmark" : "Train");
        item(l, "File size", fmt("%.1f MiB", app.result.length() / 1048576.));
        action(page, "Save ZIP", true,
            v
            -> startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT)
                                          .addCategory(Intent.CATEGORY_OPENABLE)
                                          .setType("application/zip")
                                          .putExtra(Intent.EXTRA_TITLE, "ENIGMA-Qwen3-8B.zip"),
                2));
    }

    final class Symbol extends View {
        int id, color;
        Symbol(int i, int tint) {
            super(Home.this);
            id = i;
            color = tint;
        }
        @Override
        public void onDraw(Canvas c) {
            c.scale(getWidth() / 24f, getHeight() / 24f);
            Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
            p.setColor(color);
            p.setStrokeWidth(2);
            p.setStyle(Paint.Style.STROKE);
            p.setStrokeCap(Paint.Cap.ROUND);
            p.setStrokeJoin(Paint.Join.ROUND);
            Path a = new Path();
            if (id == 0) {
                a.moveTo(6, 3.5f);
                a.lineTo(20, 12);
                a.lineTo(6, 20.5f);
                a.close();
            }
            if (id == 1) {
                for (int i = 0; i < 3; i++)
                    c.drawLine(5 + i * 7, 20, 5 + i * 7, new int[] {12, 4, 9}[i], p);
            }
            if (id == 2) {
                c.drawLine(12, 15, 12, 3, p);
                a.moveTo(7, 8);
                a.lineTo(12, 3);
                a.lineTo(17, 8);
                a.moveTo(4, 14);
                a.lineTo(4, 20);
                a.lineTo(20, 20);
                a.lineTo(20, 14);
            }
            c.drawPath(a, p);
        }
    }
    void nav() {
        LinearLayout r = row();
        r.setBackgroundColor(WHITE);
        pad(r, 18, 9);
        for (int i = 0; i < 3; i++) {
            final int index = i;
            int tint = tab == i ? PURPLE : SUB;
            LinearLayout l = column();
            l.setGravity(Gravity.CENTER);
            pad(l, 2, 8);
            l.addView(new Symbol(i, tint), size(dp(22), dp(22)));
            gap(l, 4);
            TextView name = label(new String[] {"Train", "Benchmark", "Export"}[i], 13, tint, true);
            name.setGravity(Gravity.CENTER);
            l.addView(name);
            if (tab == i)
                l.setBackground(box(SOFT, 15));
            clickable(l, v -> {
                tab = index;
                app.note = "";
                render();
            });
            r.addView(l, flex());
        }
        root.addView(r);
    }
    void render() {
        seen = app.revision;
        root.removeAllViews();
        bar = null;
        root.setKeepScreenOn(app.busy);
        header();
        ScrollView scroll = new ScrollView(this);
        scroll.setVerticalScrollBarEnabled(false);
        page = column();
        page.setPadding(dp(20), dp(3), dp(20), dp(22));
        scroll.addView(page);
        root.addView(scroll, new LinearLayout.LayoutParams(-1, 0, 1));
        boolean ready = app.model != null && app.model.ready();
        hero(ready);
        if (!app.note.isEmpty()) {
            line(page, app.note, 14,
                (app.note.startsWith("Export complete") || app.note.startsWith("Setup paused"))
                    ? GREEN
                    : 0xff973621,
                true);
            gap(page, 15);
        }
        if (app.busy) {
            runPanel();
            return;
        }
        if (app.model == null)
            return;
        if (android.system.Os.sysconf(android.system.OsConstants._SC_PAGESIZE) != 4096) {
            heading("Unsupported page size");
            line(page, "ENIGMA 1.0 needs a device with 4 KiB memory pages. No data was downloaded.", 15,
                SUB, false);
            return;
        }
        if (!ready) {
            setup();
            return;
        }
        if (tab == 2)
            exportPanel();
        else
            panel();
        nav();
    }
    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (result != RESULT_OK || data == null)
            return;
        if (request == 1) {
            List<Uri> files = new ArrayList<>();
            ClipData selected = data.getClipData();
            if (selected != null)
                for (int i = 0; i < selected.getItemCount(); i++)
                    files.add(selected.getItemAt(i).getUri());
            else if (data.getData() != null)
                files.add(data.getData());
            if (!files.isEmpty())
                app.prepare(files);
        } else if (request == 2 && data.getData() != null)
            app.export(data.getData());
    }
}
