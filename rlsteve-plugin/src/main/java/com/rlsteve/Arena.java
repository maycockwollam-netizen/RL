package com.rlsteve;

import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.World;
import org.bukkit.block.Block;
import org.bukkit.entity.ArmorStand;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

/**
 * The Minecraft world wrapper for the RL agent. Every {@link #reset()} builds a
 * FRESH random world (domain randomization), matching the way the Q-table was trained:
 *   - 6..16 trees at random positions
 *   - random spawn
 *   - 0..5 cobblestone obstacles (impassable)
 * The agent is a virtual entity (position + inventory) visualized by an armor stand.
 */
public class Arena {
    public static final int L_MAX = 3, P_MAX = 6, S_MAX = 4;
    public static final int N_ACTIONS = 6;
    private static final int ARENA_RADIUS = 10;
    private static final int MAX_WANDER = 7;    // sample range, matches the training worlds (-7..7)

    private static final Material[] LOG_MATERIALS = {
            Material.OAK_LOG, Material.SPRUCE_LOG, Material.BIRCH_LOG,
            Material.JUNGLE_LOG, Material.ACACIA_LOG, Material.DARK_OAK_LOG,
            Material.MANGROVE_LOG, Material.CHERRY_LOG
    };

    private final World world;
    private final int cx, cz;
    private final ArmorStand marker;
    private final Random rng = new Random();

    private int x, y, z;
    private int logs, planks, sticks;
    private boolean hasTable, hasPickaxe;
    private boolean initialized = false;

    private final List<int[]> treeBlocks = new ArrayList<>();        // currently placed logs
    private final List<int[]> obstacleBlocks = new ArrayList<>();    // currently placed cobblestone

    public Arena(World world, Location spawn, ArmorStand marker) {
        this.world = world;
        this.cx = spawn.getBlockX();
        this.cz = spawn.getBlockZ();
        this.marker = marker;
    }

    /** Ground level is only stable after the world is fully generated, so we
     *  compute it lazily on the first reset (not in onEnable). The whole arena box
     *  is wiped once to remove any leftover trees/obstacles from previous server
     *  sessions (their positions are not in this object's lists anymore). */
    private void ensureInit() {
        if (initialized) return;
        for (int gx = cx - ARENA_RADIUS; gx <= cx + ARENA_RADIUS; gx++) {
            for (int gz = cz - ARENA_RADIUS; gz <= cz + ARENA_RADIUS; gz++) {
                for (int yy = world.getMinHeight(); yy < world.getMaxHeight(); yy++) {
                    Material m = world.getBlockAt(gx, yy, gz).getType();
                    if (isLog(m) || m == Material.COBBLESTONE) {
                        world.getBlockAt(gx, yy, gz).setType(Material.AIR);
                    }
                }
            }
        }
        y = surfaceY(cx, cz);
        initialized = true;
        org.bukkit.Bukkit.getLogger().info("[RLSteve] arena center=" + cx + "," + cz + " groundY=" + y);
    }

    public void reset() {
        ensureInit();
        // clear previous episode's blocks (plus a safety band for any strays)
        for (int[] t : treeBlocks) world.getBlockAt(t[0], t[1], t[2]).setType(Material.AIR);
        for (int[] o : obstacleBlocks) world.getBlockAt(o[0], o[1], o[2]).setType(Material.AIR);
        for (int gx = cx - ARENA_RADIUS; gx <= cx + ARENA_RADIUS; gx++) {
            for (int gz = cz - ARENA_RADIUS; gz <= cz + ARENA_RADIUS; gz++) {
                for (int yy = y - 1; yy <= y + 8; yy++) {
                    Material m = world.getBlockAt(gx, yy, gz).getType();
                    if (isLog(m) || m == Material.COBBLESTONE) {
                        world.getBlockAt(gx, yy, gz).setType(Material.AIR);
                    }
                }
            }
        }
        treeBlocks.clear();
        obstacleBlocks.clear();

        // random trees (6..16)
        Set<String> used = new HashSet<>();
        int nTrees = 6 + rng.nextInt(11);
        int guard = 0;
        while (treeBlocks.size() < nTrees && guard++ < 2000) {
            int ox = randomOffset();
            int oz = randomOffset();
            if (ox == 0 && oz == 0) continue;
            String key = ox + "," + oz;
            if (!used.add(key)) continue;
            int ty = world.getHighestBlockYAt(cx + ox, cz + oz);
            int[] pos = {cx + ox, ty + 1, cz + oz};
            treeBlocks.add(pos);
            world.getBlockAt(pos[0], pos[1], pos[2]).setType(Material.OAK_LOG);
        }

        // random spawn (not on a tree)
        int sx, sz;
        do {
            sx = randomOffset();
            sz = randomOffset();
        } while (used.contains(sx + "," + sz) || (sx == 0 && sz == 0));
        x = cx + sx;
        z = cz + sz;
        y = surfaceY(x, z);

        // random obstacles (0..5)
        int nObst = rng.nextInt(6);
        int oc = 0, g2 = 0;
        while (oc < nObst && g2++ < 1000) {
            int ox = randomOffset();
            int oz = randomOffset();
            if (ox == 0 && oz == 0) continue;
            String key = ox + "," + oz;
            if (used.contains(key) || (cx + ox == x && cz + oz == z)) continue;
            used.add(key);
            int ty = world.getHighestBlockYAt(cx + ox, cz + oz);
            int[] pos = {cx + ox, ty + 1, cz + oz};
            obstacleBlocks.add(pos);
            world.getBlockAt(pos[0], pos[1], pos[2]).setType(Material.COBBLESTONE);
            oc++;
        }

        logs = 0;
        planks = 0;
        sticks = 0;
        hasTable = false;
        hasPickaxe = false;
        moveMarker();
        StringBuilder tb = new StringBuilder("[RLArena] ep trees:");
        for (int[] t : treeBlocks) tb.append(" (").append(t[0] - cx).append(',').append(t[2] - cz).append(')');
        tb.append(" obst:");
        for (int[] o : obstacleBlocks) tb.append(" (").append(o[0] - cx).append(',').append(o[2] - cz).append(')');
        tb.append(" spawn=(").append(x - cx).append(',').append(z - cz).append(')');
        org.bukkit.Bukkit.getLogger().info(tb.toString());
    }

    private int randomOffset() {
        return rng.nextInt(2 * MAX_WANDER + 1) - MAX_WANDER; // -7..7
    }

    // ---------- helpers ----------
    private boolean solid(int bx, int by, int bz) {
        return world.getBlockAt(bx, by, bz).getType().isSolid();
    }

    private boolean walkable(int bx, int by, int bz) {
        return world.getBlockAt(bx, by, bz).getType() == Material.AIR;
    }

    private int surfaceY(int bx, int bz) {
        return world.getHighestBlockYAt(bx, bz) + 1;
    }

    private void moveMarker() {
        if (marker != null) marker.teleport(new Location(world, x + 0.5, y, z + 0.5));
    }

    private boolean atObstacle(int nx, int nz) {
        for (int[] o : obstacleBlocks) {
            if (o[0] == nx && o[2] == nz) return true;
        }
        return false;
    }

    // ---------- actions ----------
    /** @return true if the move succeeded. dx/dz are cardinal deltas. */
    public boolean move(int dx, int dz) {
        int gx = x + dx, gz = z + dz;
        if (Math.abs(gx - cx) > ARENA_RADIUS || Math.abs(gz - cz) > ARENA_RADIUS) return false;
        if (atObstacle(gx, gz)) return false;
        if (walkable(gx, y, gz) && solid(gx, y - 1, gz)) { x = gx; z = gz; moveMarker(); return true; }
        if (walkable(gx, y - 1, gz) && solid(gx, y - 2, gz)) { x = gx; y = y - 1; z = gz; moveMarker(); return true; }
        if (walkable(gx, y + 1, gz) && solid(gx, y, gz)) { x = gx; y = y + 1; z = gz; moveMarker(); return true; }
        return false;
    }

    /** @return true if a log was mined and added to the inventory. */
    public boolean mine() {
        for (int dx = -1; dx <= 1; dx++) {
            for (int dz = -1; dz <= 1; dz++) {
                if (dx == 0 && dz == 0) continue;
                Block b = world.getBlockAt(x + dx, y, z + dz);
                if (isLog(b.getType())) {
                    b.setType(Material.AIR);
                    logs++;
                    return true;
                }
            }
        }
        return false;
    }

    /** @return which item was crafted: pickaxe, table, sticks, planks, or none. */
    public String craft() {
        if (hasTable && planks >= 3 && sticks >= 2) {
            planks -= 3;
            sticks -= 2;
            hasPickaxe = true;
            return "pickaxe";
        }
        if (!hasTable && planks >= 4) { planks -= 4; hasTable = true; return "table"; }
        if (planks >= 2) { planks -= 2; sticks += 4; return "sticks"; }
        if (logs >= 1) { logs -= 1; planks += 4; return "planks"; }
        return "none";
    }

    public boolean done() { return hasPickaxe; }

    private static boolean isLog(Material m) {
        for (Material lm : LOG_MATERIALS) if (lm == m) return true;
        return false;
    }

    // ---------- state ----------
    public String state() {
        int l = Math.min(logs, 3);
        int p = Math.min(planks, 6);
        int s = Math.min(sticks, 4);
        int t = hasTable ? 1 : 0;
        return "l" + l + "p" + p + "s" + s + "t" + t + "d" + treeDist();
    }

    /** Flat state index matching the Python training encoding (dx/dz = tree direction). */
    public int stateIndex() {
        int l = Math.min(logs, 3);
        int p = Math.min(planks, 6);
        int s = Math.min(sticks, 4);
        int t = hasTable ? 1 : 0;
        int d = treeDist();
        int[] dir = nearestTreeDir();
        return ((((((l * (P_MAX + 1) + p) * (S_MAX + 1) + s) * 2 + t) * 3 + d) * 3 + (dir[0] + 1)) * 3 + (dir[1] + 1));
    }

    public int treeDist() {
        int best = Integer.MAX_VALUE;
        for (int[] tr : treeBlocks) {
            if (isLog(world.getBlockAt(tr[0], tr[1], tr[2]).getType())) {
                int d = Math.max(Math.abs(tr[0] - x), Math.abs(tr[1] - z));
                best = Math.min(best, d);
            }
        }
        if (best == Integer.MAX_VALUE) return 2;
        if (best <= 1) return 0;
        if (best <= 4) return 1;
        return 2;
    }

    private int[] nearestTreeDir() {
        int bx = 0, bz = 0, best = Integer.MAX_VALUE;
        for (int[] tr : treeBlocks) {
            if (isLog(world.getBlockAt(tr[0], tr[1], tr[2]).getType())) {
                int d = Math.max(Math.abs(tr[0] - x), Math.abs(tr[1] - z));
                if (d < best) { best = d; bx = tr[0]; bz = tr[1]; }
            }
        }
        if (best == Integer.MAX_VALUE) return new int[]{0, 0};
        return new int[]{Integer.compare(bx, x), Integer.compare(bz, z)};
    }

    /** Legal actions this tick (mirrors the Python valid_mask). */
    public boolean[] validActions() {
        boolean[] m = new boolean[6];
        int[][] dirs = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
        for (int a = 0; a < 4; a++) {
            int gx = x + dirs[a][0], gz = z + dirs[a][1];
            boolean inside = Math.abs(gx - cx) <= ARENA_RADIUS && Math.abs(gz - cz) <= ARENA_RADIUS;
            boolean blocked = atObstacle(gx, gz);
            for (int[] tr : treeBlocks) {
                if (isLog(world.getBlockAt(tr[0], tr[1], tr[2]).getType()) && tr[0] == gx && tr[2] == gz) {
                    blocked = true;
                    break;
                }
            }
            m[a] = inside && !blocked;
        }
        Outer:
        for (int dx = -1; dx <= 1; dx++) {
            for (int dz = -1; dz <= 1; dz++) {
                if (dx == 0 && dz == 0) continue;
                if (isLog(world.getBlockAt(x + dx, y, z + dz).getType())) { m[4] = true; break Outer; }
            }
        }
        m[5] = (hasTable && planks >= 3 && sticks >= 2) || (!hasTable && planks >= 4)
                || (planks >= 2) || (logs >= 1);
        boolean any = false;
        for (boolean b : m) any |= b;
        if (!any) java.util.Arrays.fill(m, true);
        return m;
    }

    // ---------- inventory getters ----------
    public int getX() { return x; }
    public int getZ() { return z; }
    public int getY() { return y; }
    public int getLogs() { return logs; }
    public int getPlanks() { return planks; }
    public int getSticks() { return sticks; }
    public boolean hasTable() { return hasTable; }
    public boolean hasPickaxe() { return hasPickaxe; }
}
