package org.enigma.pixel;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.*;
import java.util.zip.*;
import org.json.*;

final class Report {
    static final int FACTORS = 21823488 * 4;
    static final int STATE_BYTES = FACTORS * 3 + 268;
    static final String[] LAYERS = {
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};
    static final String[] LOGS = {"step0.json", "step1.json", "trace.csv", "usage.csv", "native.log"};
    final Model m;
    Report(Model m) {
        this.m = m;
    }

    void clear() {
        for (String path : LOGS) m.file(path).delete();
        for (int i = 0; i < 2; i++) m.file("state" + i + ".bin").delete();
    }
    static void require(boolean b, String msg) throws IOException {
        if (!b)
            throw new IOException(msg);
    }

    JSONObject collect(int appPeak) throws Exception {
        JSONObject result = new JSONObject();
        JSONArray steps = new JSONArray();
        double total = 0, lr = 1e-4;
        long reads = 0;
        boolean available = true;
        for (int i = 0; i < 2; i++) {
            JSONObject raw = new JSONObject(Model.text(m.file("step" + i + ".json")));
            require(raw.getInt("step") == i && raw.getInt("count") == i + 1
                    && raw.getInt("position") == 10 + i
                    && raw.getInt("tokens") == new int[] {795, 1142}[i]
                    && raw.getInt("supervised") == new int[] {518, 842}[i] && raw.getInt("seed") == 142
                    && raw.getInt("philox") == new int[] {17136, 37152}[i]
                    && raw.getDouble("lr") == lr&& raw.getDouble("norm") > 0
                    && raw.getDouble("seconds") > 0,
                "Unexpected training state at step " + (i + 1));
            lr = raw.getDouble("next_lr");
            JSONArray losses = raw.getJSONArray("losses");
            require(losses.length() == 16 && lr > 0, "Unexpected optimizer schedule");
            double sum = 0;
            for (int k = 0; k < 16; k++) {
                double x = losses.getDouble(k);
                require(Double.isFinite(x) && x > 0, "Non-finite loss");
                sum += x;
            }
            File state = m.file("state" + i + ".bin");
            require(state.length() == STATE_BYTES, "Incomplete snapshot");
            MessageDigest hash = MessageDigest.getInstance("SHA-256");
            try (InputStream in = new FileInputStream(state)) {
                int n;
                while ((n = in.read(m.buf)) != -1) hash.update(m.buf, 0, n);
            }
            try (RandomAccessFile in = new RandomAccessFile(state, "r")) {
                in.seek(STATE_BYTES - 12);
                for (String key : new String[] {"count", "position", "philox"})
                    require(
                        Integer.reverseBytes(in.readInt()) == raw.getInt(key), "State counter mismatch");
            }
            JSONObject step = new JSONObject();
            for (String k : new String[] {"step", "seconds", "tokens", "supervised", "norm", "lr",
                     "next_lr", "losses", "seed", "count", "position", "philox", "physical", "direct"})
                step.put(k, raw.get(k));
            step.put("state_sha256", Model.hex(hash.digest())).put("loss", sum);
            steps.put(step);
            total += raw.getDouble("seconds");
            long r = raw.getLong("physical");
            if (r < 0)
                available = false;
            else
                reads += r;
        }
        require(!steps.getJSONObject(0)
                     .getString("state_sha256")
                     .equals(steps.getJSONObject(1).getString("state_sha256")),
            "State did not advance");
        long pss = 0, hwm = 0;
        try (BufferedReader br = new BufferedReader(new FileReader(m.file("usage.csv")))) {
            br.readLine();
            String line;
            while ((line = br.readLine()) != null) {
                String[] fields = line.split(",");
                pss = Math.max(pss, Long.parseLong(fields[3]));
                hwm = Math.max(hwm, Long.parseLong(fields[6]));
            }
        }
        return result.put("seconds", total)
            .put("steps", steps)
            .put("peak_pss_gib", pss > 0 ? pss / 1048576. : JSONObject.NULL)
            .put("peak_rss_gib", hwm > 0 ? hwm / 1048576. : JSONObject.NULL)
            .put("app_sampled_pss_gib", appPeak > 0 ? appPeak / 1048576. : JSONObject.NULL)
            .put("read_bytes", available ? reads : JSONObject.NULL);
    }
    static JSONObject compare(JSONObject base, JSONObject fast) throws Exception {
        JSONArray checks = new JSONArray();
        boolean ok = true;
        for (int i = 0; i < 2; i++) {
            JSONObject a = base.getJSONArray("steps").getJSONObject(i),
                       b = fast.getJSONArray("steps").getJSONObject(i);
            JSONObject check = new JSONObject();
            for (String key : new String[] {"state_sha256", "losses", "norm", "lr", "next_lr", "seed",
                     "philox", "position", "count"}) {
                boolean same = a.get(key).toString().equals(b.get(key).toString());
                check.put(key, same);
                ok &= same;
            }
            checks.put(check);
        }
        return new JSONObject()
            .put("matched", ok)
            .put("checks", checks)
            .put("speedup", base.getDouble("seconds") / fast.getDouble("seconds"));
    }
    static void entry(ZipOutputStream out, String path, String content) throws IOException {
        out.putNextEntry(new ZipEntry(path));
        out.write(content.getBytes(StandardCharsets.UTF_8));
        out.closeEntry();
    }
    void logs(ZipOutputStream out, String mode) throws Exception {
        for (String path : LOGS) {
            File file = m.file(path);
            out.putNextEntry(new ZipEntry(mode + "/" + path));
            try (InputStream in = new FileInputStream(file)) {
                int n;
                while ((n = in.read(m.buf)) != -1) out.write(m.buf, 0, n);
            }
            out.closeEntry();
        }
    }
    void adapter(ZipOutputStream out, JSONObject summary) throws Exception {
        JSONObject header = new JSONObject().put("__metadata__", new JSONObject().put("format", "pt"));
        int pos = 0;
        for (int i = 0; i < 36; i++)
            for (int k = 0; k < 7; k++) {
                String prefix = "base_model.model.model.layers." + i + "."
                    + (k < 4 ? "self_attn" : "mlp") + "." + LAYERS[k];
                int d = k == 6 ? 12288 : 4096,
                    n = new int[] {4096, 1024, 1024, 4096, 12288, 12288, 4096}[k];
                for (int side = 0; side < 2; side++) {
                    int end = pos + 32 * (side == 0 ? d : n);
                    JSONObject tensor =
                        new JSONObject()
                            .put("dtype", "F32")
                            .put("shape", new JSONArray().put(side == 0 ? 8 : n).put(side == 0 ? d : 8))
                            .put("data_offsets", new JSONArray().put(pos).put(end));
                    header.put(prefix + ".lora_" + (side == 0 ? "A" : "B") + ".weight", tensor);
                    pos = end;
                }
            }
        require(pos == FACTORS, "Parameter shape mismatch");
        byte[] data = header.toString().getBytes(StandardCharsets.UTF_8);
        int length = (data.length + 7) & ~7;
        out.putNextEntry(new ZipEntry("adapter/adapter_model.safetensors"));
        out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(length).array());
        out.write(data);
        for (int i = data.length; i < length; i++) out.write(32);
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream in = new FileInputStream(m.file("state1.bin"))) {
            while (pos > 0) {
                int n = in.read(m.buf, 0, Math.min(m.buf.length, pos));
                require(n > 0, "Short factor data");
                digest.update(m.buf, 0, n);
                out.write(m.buf, 0, n);
                pos -= n;
            }
        }
        out.closeEntry();
        String hash = Model.hex(digest.digest());
        require(!hash.equals(m.manifest.getString("initial_factors_sha256")), "Unchanged LoRA factors");
        summary.put("updated_factors_sha256", hash);
        JSONObject cfg = new JSONObject()
                             .put("base_model_name_or_path", m.manifest.getString("repo"))
                             .put("revision", m.manifest.getString("revision"))
                             .put("inference_mode", true)
                             .put("peft_type", "LORA")
                             .put("task_type", "CAUSAL_LM")
                             .put("bias", "none")
                             .put("r", 8)
                             .put("lora_alpha", 32)
                             .put("lora_dropout", 0.05)
                             .put("target_modules", new JSONArray(Arrays.asList(LAYERS)));
        entry(out, "adapter/adapter_config.json", cfg.toString(2));
    }
}
