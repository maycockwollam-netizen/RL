package com.rlsteve;

import org.bukkit.entity.ArmorStand;
import org.bukkit.Bukkit;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;

/**
 * Loads a trained Q-table (same encoding as the Python simple-env training) and lets
 * the bot act greedily in the real server world, respecting legal-action masking.
 */
public class Brain {
    private static final int[][] MOVE_D = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
    private static final String[] ACTION_NAME = {"N", "S", "E", "W", "MINE", "CRAFT"};

    private final Map<Integer, double[]> q = new HashMap<>();
    private final Random rng = new Random();

    public Brain(InputStream bundled, Path override) throws Exception {
        InputStream in = null;
        try {
            if (override != null && Files.exists(override)) {
                Bukkit.getLogger().info("[RLBrain] loading weights from " + override);
                in = Files.newInputStream(override);
            } else {
                Bukkit.getLogger().info("[RLBrain] loading bundled weights");
                in = bundled;
            }
            BufferedReader br = new BufferedReader(new InputStreamReader(in));
            String line;
            int n = 0;
            while ((line = br.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty() || line.startsWith("#")) continue;
                String[] parts = line.split("\\s+");
                int idx = Integer.parseInt(parts[0]);
                double[] vals = new double[Arena.N_ACTIONS];
                for (int i = 0; i < Arena.N_ACTIONS; i++) vals[i] = Double.parseDouble(parts[i + 1]);
                q.put(idx, vals);
                n++;
            }
            Bukkit.getLogger().info("[RLBrain] loaded " + n + " states");
        } finally {
            if (in != null && in != bundled) in.close();
        }
    }

    /** Greedy action over legal actions (illegal actions are ignored). */
    public int chooseAction(Arena arena) {
        int idx = arena.stateIndex();
        double[] row = q.get(idx);
        boolean[] valid = arena.validActions();
        if (row == null) {
            // unseen state -> random legal action
            return randomLegal(valid);
        }
        int best = -1;
        double bestVal = Double.NEGATIVE_INFINITY;
        for (int a = 0; a < Arena.N_ACTIONS; a++) {
            if (valid[a] && row[a] > bestVal) {
                bestVal = row[a];
                best = a;
            }
        }
        if (best < 0) return randomLegal(valid);
        return best;
    }

    private int randomLegal(boolean[] valid) {
        java.util.List<Integer> opts = new java.util.ArrayList<>();
        for (int a = 0; a < Arena.N_ACTIONS; a++) if (valid[a]) opts.add(a);
        return opts.get(rng.nextInt(opts.size()));
    }

    /** Execute an action index in the real arena. */
    public int apply(Arena arena, int action) {
        if (action < 4) {
            arena.move(MOVE_D[action][0], MOVE_D[action][1]);
            return action;
        }
        if (action == 4) {
            arena.mine();
            return action;
        }
        arena.craft();
        return action;
    }

    public int stateCount() { return q.size(); }

    public String describe(Arena arena) {
        int idx = arena.stateIndex();
        double[] row = q.get(idx);
        boolean[] valid = arena.validActions();
        StringBuilder sb = new StringBuilder();
        sb.append("state=").append(idx).append(" (").append(arena.state()).append(") legal=");
        for (int a = 0; a < Arena.N_ACTIONS; a++) if (valid[a]) sb.append(ACTION_NAME[a]).append(' ');
        if (row != null) {
            sb.append("| Q:");
            for (int a = 0; a < Arena.N_ACTIONS; a++) sb.append(' ').append(ACTION_NAME[a]).append('=').append(Math.round(row[a]));
            sb.append(" | act=").append(ACTION_NAME[chooseAction(arena)]);
        } else {
            sb.append("| (state chua thay trong Q)");
        }
        return sb.toString();
    }
}