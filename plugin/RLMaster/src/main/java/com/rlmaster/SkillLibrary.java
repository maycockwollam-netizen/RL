package com.rlmaster;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import org.bukkit.plugin.java.JavaPlugin;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/** Loads every trained skill (bundled JSON weights) into memory. */
public class SkillLibrary {
    private final Map<String, SkillNet> skills = new TreeMap<>();

    public void load(JavaPlugin plugin) {
        Gson g = new Gson();
        InputStream idx = plugin.getResource("skills/index.txt");
        if (idx == null) throw new IllegalStateException("missing skills/index.txt");
        try (BufferedReader br = new BufferedReader(new InputStreamReader(idx))) {
            String line;
            int n = 0;
            while ((line = br.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) continue;
                InputStream js = plugin.getResource("skills/" + line);
                if (js == null) continue;
                JsonObject o = g.fromJson(new InputStreamReader(js), JsonObject.class);
                SkillNet net = new SkillNet(
                        o.get("skill_id") != null ? o.get("skill_id").getAsString() : line,
                        o.get("in_dim").getAsInt(), o.get("out_dim").getAsInt(),
                        parseMat(o.getAsJsonArray("w1")), parseVec(o.getAsJsonArray("b1")),
                        parseMat(o.getAsJsonArray("w2")), parseVec(o.getAsJsonArray("b2")),
                        parseMat(o.getAsJsonArray("w3")), parseVec(o.getAsJsonArray("b3")));
                skills.put(line, net);
                n++;
            }
            plugin.getLogger().info("[RLMaster] skill library loaded: " + n + " skills");
        } catch (Exception e) {
            plugin.getLogger().severe("[RLMaster] load fail: " + e.getMessage());
        }
    }

    private java.util.List<List<Double>> parseMat(com.google.gson.JsonArray a) {
        java.util.List<List<Double>> out = new ArrayList<>();
        for (var row : a) {
            List<Double> r = new ArrayList<>();
            for (var v : row.getAsJsonArray()) r.add(v.getAsDouble());
            out.add(r);
        }
        return out;
    }

    private List<Double> parseVec(com.google.gson.JsonArray a) {
        List<Double> out = new ArrayList<>();
        for (var v : a) out.add(v.getAsDouble());
        return out;
    }

    public SkillNet get(String id) { return skills.get(id); }
    public Map<String, SkillNet> all() { return skills; }
    public int size() { return skills.size(); }
}