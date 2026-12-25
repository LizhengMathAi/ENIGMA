package org.enigma.pixel;

import android.content.ContentResolver;
import android.database.Cursor;
import android.net.Uri;
import android.os.StatFs;
import android.provider.OpenableColumns;
import java.io.*;
import java.net.*;
import java.security.MessageDigest;
import java.util.*;
import java.util.zip.*;
import org.json.JSONObject;

/** Only verified data crosses the boundary into the native trainer. */
final class Model {
    static final String[] NAMES = {"plan.bin", "init.bin", "embed.bin", "lex.bin", "weights.bin"};
    // Stored entries in a pinned ZIP64 object. Never follow a mutable branch for byte ranges.
    static final long[] START = {2180548202L, 1276531955L, 31868087L, 1363826222L, 2180590053L};
    static final long ARCHIVE_BYTES = 12284933821L;
    static final String URL = "https://huggingface.co/UniversalAlgorithmic/ENIGMA/resolve/"
        + "843bd855f5cd184fe83e8dc2622bc7321100a0f4/downloads/ENIGMA-Pixel8-Windows-x64.zip";
    static final long RESERVE = 1536L << 20;
    final Session app;
    final File dir;
    final JSONObject manifest, files;
    final long total;
    final byte[] buf = new byte[512 << 10];

    Model(Session app) throws Exception {
        this.app = app;
        dir = new File(app.getNoBackupFilesDir(), "model");
        if (!dir.isDirectory() && !dir.mkdirs())
            throw new IOException("Storage unavailable");
        try (InputStream in = app.getAssets().open("manifest.json")) {
            manifest = new JSONObject(read(in));
        }
        files = manifest.getJSONObject("files");
        long n = 0;
        for (String name : NAMES) n += size(name);
        total = n;
    }
    static String read(InputStream in) throws IOException {
        ByteArrayOutputStream dst = new ByteArrayOutputStream();
        byte[] b = new byte[8192];
        int n;
        while ((n = in.read(b)) != -1) dst.write(b, 0, n);
        return dst.toString("UTF-8");
    }
    static String text(File file) throws IOException {
        try (InputStream in = new FileInputStream(file)) {
            return read(in);
        }
    }
    File file(String name) {
        return new File(dir, name);
    }
    long size(String name) {
        return files.optJSONObject(name).optLong("bytes");
    }
    boolean present(String name) {
        return file(name).length() == size(name);
    }
    boolean ready() {
        for (String name : NAMES)
            if (!present(name))
                return false;
        return true;
    }
    long verified() {
        long n = 0;
        for (String name : NAMES)
            if (present(name))
                n += size(name);
        return n;
    }
    long partial() {
        long n = 0;
        for (String name : NAMES)
            if (!present(name))
                n += file(name + ".part").length();
        return n;
    }
    void space(long need) throws IOException {
        if (new StatFs(dir.getPath()).getAvailableBytes() < need + RESERVE)
            throw new IOException(String.format(
                Locale.US, "Free %.1f GiB on your phone, then retry.", (need + RESERVE) / 1073741824.));
    }
    static String hex(byte[] bytes) {
        StringBuilder s = new StringBuilder();
        for (byte b : bytes) s.append(String.format(Locale.US, "%02x", b & 255));
        return s.toString();
    }
    void update(String label, String name, long n, long done) {
        app.progress(label,
            name + "  ·  "
                + String.format(
                    Locale.US, "%.2f / %.2f GiB", (done + n) / 1073741824., total / 1073741824.),
            (done + n) / (double) total);
    }
    void cancelled() throws InterruptedIOException {
        if (app.cancel)
            throw new InterruptedIOException("Paused. Your verified files are safe.");
    }
    void check(String name, File part, long done) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        try (InputStream in = new FileInputStream(part)) {
            int n;
            long pos = 0;
            while ((n = in.read(buf)) != -1) {
                cancelled();
                md.update(buf, 0, n);
                pos += n;
                update("Checking integrity", name, pos, done);
            }
        }
        finish(name, part, md);
    }
    void finish(String name, File part, MessageDigest md) throws Exception {
        if (part.length() != size(name)
            || !hex(md.digest()).equals(files.getJSONObject(name).getString("sha256"))) {
            part.delete();
            throw new IOException(name + " did not pass SHA-256 verification. Retry the download.");
        }
        if (!part.renameTo(file(name)))
            throw new IOException("Could not save " + name);
    }
    void download() throws Exception {
        space(Math.max(0, total - verified() - partial()));
        for (int i = 0; i < NAMES.length; i++) {
            String name = NAMES[i];
            if (present(name))
                continue;
            long done = verified();
            File part = file(name + ".part");
            if (part.length() > size(name))
                part.delete();
            int retries = 0;
            while (part.length() < size(name)) {
                cancelled();
                long pos = part.length();
                long count = Math.min(64L << 20, size(name) - pos);
                long start = START[i] + pos, last = start + count - 1;
                update("Downloading", name, pos, done);
                HttpURLConnection c = (HttpURLConnection) new URL(URL).openConnection();
                try {
                    c.setConnectTimeout(20000);
                    c.setReadTimeout(30000);
                    c.setRequestProperty("Range", "bytes=" + start + "-" + last);
                    c.setRequestProperty("Accept-Encoding", "identity");
                    c.setInstanceFollowRedirects(true);
                    int status = c.getResponseCode();
                    if (status != 206
                        || !("bytes " + start + "-" + last + "/" + ARCHIVE_BYTES)
                                .equals(c.getHeaderField("Content-Range")))
                        throw new IOException("Invalid range response (" + status + ")");
                    try (InputStream in = c.getInputStream();
                         FileOutputStream out = new FileOutputStream(part, true)) {
                        while (count > 0) {
                            cancelled();
                            int n = in.read(buf, 0, (int) Math.min(count, buf.length));
                            if (n <= 0)
                                throw new EOFException();
                            out.write(buf, 0, n);
                            count -= n;
                            pos += n;
                            update("Downloading", name, pos, done);
                        }
                    }
                    retries = 0;
                } catch (IOException ex) {
                    cancelled();
                    if (++retries > 4)
                        throw new IOException(
                            "Download paused. Check your network and tap Resume, or import a local ZIP.",
                            ex);
                    app.progress(
                        "Reconnecting", "Attempt " + retries + " of 4", (done + pos) / (double) total);
                    Thread.sleep(800L * retries);
                } finally {
                    c.disconnect();
                }
            }
            check(name, part, done);
        }
    }

    void copy(String name, InputStream in) throws Exception {
        if (present(name))
            return;
        long done = verified();
        File part = file(name + ".part");
        space(Math.max(0, size(name) - part.length()));
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        try (FileOutputStream out = new FileOutputStream(part)) {
            long n = 0;
            while (n < size(name)) {
                cancelled();
                int read = in.read(buf, 0, (int) Math.min(size(name) - n, buf.length));
                if (read <= 0)
                    throw new EOFException(name + " is incomplete");
                md.update(buf, 0, read);
                out.write(buf, 0, read);
                n += read;
                update("Importing and verifying", name, n, done);
            }
        } catch (Exception e) {
            part.delete();
            throw e;
        }
        finish(name, part, md);
    }
    void load(List<Uri> selection) throws Exception {
        ContentResolver cr = app.getContentResolver();
        List<String> allowed = Arrays.asList(NAMES);
        for (Uri uri : selection) {
            if (!ContentResolver.SCHEME_CONTENT.equals(uri.getScheme()))
                throw new IOException("Choose a local document.");
            String display = "";
            try (Cursor c =
                     cr.query(uri, new String[] {OpenableColumns.DISPLAY_NAME}, null, null, null)) {
                if (c != null && c.moveToFirst())
                    display = c.getString(0);
            }
            try (InputStream stream = cr.openInputStream(uri)) {
                if (stream == null)
                    throw new IOException("Document unavailable");
                if (allowed.contains(display)) {
                    copy(display, stream);
                    continue;
                }
                if (!display.toLowerCase(Locale.US).endsWith(".zip"))
                    throw new IOException("Choose the ENIGMA ZIP or the five payload .bin files.");
                space(Math.max(0, total - verified() - partial()));
                // Seek directly to the stored entries on local ZIP64 providers.
                if (stream instanceof FileInputStream) {
                    java.nio.channels.FileChannel channel = ((FileInputStream) stream).getChannel();
                    boolean seekable = false;
                    try {
                        seekable = channel.size() == ARCHIVE_BYTES;
                    } catch (IOException ignored) {
                    }
                    if (seekable) {
                        for (int i = 0; i < NAMES.length; i++) {
                            channel.position(START[i]);
                            copy(NAMES[i], stream);
                        }
                        return;
                    }
                }
                // No paths from the ZIP are ever opened. Accept only known basenames, sizes and hashes.
                try (ZipInputStream zip =
                         new ZipInputStream(new BufferedInputStream(stream, 256 << 10))) {
                    int entries = 0;
                    for (ZipEntry entry; (entry = zip.getNextEntry()) != null;) {
                        cancelled();
                        String name = new File(entry.getName()).getName();
                        if (++entries > 512)
                            throw new IOException("Unexpected archive layout");
                        if (!entry.isDirectory() && allowed.contains(name)) {
                            if (entry.getSize() >= 0 && entry.getSize() != size(name))
                                throw new IOException("Unexpected size for " + name);
                            copy(name, zip);
                            if (ready())
                                return;
                        }
                        zip.closeEntry();
                    }
                }
            }
        }
        if (!ready())
            throw new IOException("Some files are missing. Select the remaining files or tap Download.");
    }
}
