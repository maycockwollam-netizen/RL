package com.rlsteve;

import java.util.HashMap;
import java.util.Map;
import java.util.Random;

/** Tabular Q-learning with epsilon-greedy exploration. */
public class QTable {
    private final Map<String, double[]> q = new HashMap<>();
    private final Random rng = new Random();
    private final int nActions;
    private final double alpha = 0.15;
    private final double gamma = 0.95;
    private final double epsilonMin = 0.02;
    private final double epsilonDecay = 0.985;
    private double epsilon = 1.0;

    public QTable(int nActions) {
        this.nActions = nActions;
    }

    public Map<String, double[]> table() { return q; }

    public int choose(String state) {
        double[] row = q.computeIfAbsent(state, k -> new double[nActions]);
        if (rng.nextDouble() < epsilon) return rng.nextInt(nActions);
        int best = 0;
        for (int i = 1; i < nActions; i++) if (row[i] > row[best]) best = i;
        return best;
    }

    public void update(String s, int a, double r, String s2) {
        double[] row = q.computeIfAbsent(s, k -> new double[nActions]);
        double[] next = q.computeIfAbsent(s2, k -> new double[nActions]);
        double maxNext = 0;
        for (double v : next) maxNext = Math.max(maxNext, v);
        row[a] += alpha * (r + gamma * maxNext - row[a]);
    }

    /** Decay exploration once per episode (not per step) for longer exploration. */
    public void decay() {
        epsilon = Math.max(epsilonMin, epsilon * epsilonDecay);
    }

    public double epsilon() { return epsilon; }
    public int size() { return q.size(); }
}