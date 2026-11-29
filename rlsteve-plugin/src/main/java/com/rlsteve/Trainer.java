package com.rlsteve;

import org.bukkit.Bukkit;

import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;

/**
 * Runs Q-learning episodes against the Arena. Each episode: reset the world,
 * let the agent act until it crafts a wooden pickaxe (goal) or runs out of
 * steps, log the result to CSV, repeat.
 */
public class Trainer {
    public static final int N_ACTIONS = 6; // N, S, E, W, MINE, CRAFT
    private static final int[][] DIRS = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
    private static final int MAX_STEPS = 300;

    private final Arena arena;
    private final QTable q;
    private final PrintWriter csv;

    private boolean running = false;
    private int episode = 0;
    private int stepsInEpisode = 0;
    private double episodeReward = 0;

    public Trainer(Arena arena, QTable q, String csvPath) throws IOException {
        this.arena = arena;
        this.q = q;
        boolean fresh = !new java.io.File(csvPath).exists();
        this.csv = new PrintWriter(new FileWriter(csvPath, true), true);
        if (fresh) {
            csv.println("episode,steps,reward,logs,planks,sticks,table,pickaxe,epsilon");
        }
    }

    public void start() {
        running = true;
        episode = 0;
        startEpisode();
        Bukkit.getLogger().info("[RLSteve] Training started.");
    }

    public void stop() {
        running = false;
        Bukkit.getLogger().info("[RLSteve] Training stopped.");
    }

    public boolean isRunning() { return running; }

    /** Called once per server tick; runs several RL steps for speed. */
    public void tick() {
        if (!running) return;
        for (int i = 0; i < 10; i++) {
            if (!running) return;
            step();
        }
    }

    private void step() {
        String s = arena.state();
        int dOld = arena.treeDist();
        int a = q.choose(s);
        double r = apply(a);
        String s2 = arena.state();
        int dNew = arena.treeDist();
        // direct approach bonus: reward shrinking the distance to the nearest tree
        r += 1.5 * (dOld - dNew);
        if (!arena.done()) r -= 0.02; // small per-step time penalty
        q.update(s, a, r, s2);
        episodeReward += r;
        stepsInEpisode++;
        if (arena.done() || stepsInEpisode >= MAX_STEPS) endEpisode();
    }

    private double apply(int a) {
        if (a < 4) return arena.move(DIRS[a][0], DIRS[a][1]) ? 0.0 : -0.1;
        if (a == 4) return arena.mine() ? 2.0 : -0.15;
        switch (arena.craft()) {
            case "pickaxe": return 150.0;
            case "table": return 20.0;
            case "sticks": return 10.0;
            case "planks": return 8.0;
            default: return -0.1;
        }
    }

    private void endEpisode() {
        String line = episode + "," + stepsInEpisode + "," + Math.round(episodeReward * 100) / 100.0
                + "," + arena.getLogs() + "," + arena.getPlanks() + "," + arena.getSticks()
                + "," + (arena.hasTable() ? 1 : 0) + "," + (arena.hasPickaxe() ? 1 : 0)
                + "," + Math.round(q.epsilon() * 1000) / 1000.0;
        csv.println(line);
        q.decay();
        Bukkit.getLogger().info(String.format(
                "[RLSteve] Ep %d end | steps=%d reward=%.1f | logs=%d planks=%d sticks=%d table=%d pickaxe=%d | eps=%.3f",
                episode, stepsInEpisode, episodeReward, arena.getLogs(), arena.getPlanks(),
                arena.getSticks(), arena.hasTable() ? 1 : 0, arena.hasPickaxe() ? 1 : 0, q.epsilon()));
        episode++;
        startEpisode();
    }

    private void startEpisode() {
        arena.reset();
        stepsInEpisode = 0;
        episodeReward = 0;
    }

    public int episode() { return episode; }
}