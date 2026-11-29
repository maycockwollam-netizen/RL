package com.rlsteve;

import org.bukkit.Bukkit;
import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.command.Command;
import org.bukkit.command.CommandSender;
import org.bukkit.entity.ArmorStand;
import org.bukkit.plugin.java.JavaPlugin;

import java.io.File;

public class RLStevePlugin extends JavaPlugin {
    private static final int BRAIN_STEPS_PER_TICK = 5;

    private Arena arena;
    private QTable qTable;
    private Trainer trainer;
    private Brain brain;
    private boolean brainRunning = false;
    private int brainSteps = 0;

    @Override
    public void onEnable() {
        World world = Bukkit.getWorlds().get(0);
        Location spawn = world.getSpawnLocation();
        ArmorStand marker = world.spawn(spawn, ArmorStand.class, as -> {
            as.setInvisible(true);
            as.setGlowing(true);
            as.setCustomName("RL Steve");
            as.setCustomNameVisible(true);
            as.setGravity(false);
            as.setCollidable(false);
        });
        arena = new Arena(world, spawn, marker);
        qTable = new QTable(Trainer.N_ACTIONS);
        if (!getDataFolder().exists()) getDataFolder().mkdirs();
        File csv = new File(getDataFolder(), "rlsteve-result.csv");
        try {
            trainer = new Trainer(arena, qTable, csv.getAbsolutePath());
        } catch (Exception e) {
            getLogger().severe("Failed to init trainer: " + e.getMessage());
            return;
        }
        try {
            brain = new Brain(getResource("qweights.txt"), new File(getDataFolder(), "qweights.txt").toPath());
        } catch (Exception e) {
            getLogger().warning("No brain weights loaded: " + e.getMessage());
        }
        getServer().getScheduler().runTaskTimer(this, this::tick, 0L, 1L);
        getLogger().info("RLSteve enabled. Brain states=" + (brain != null ? brain.stateCount() : 0)
                + ". /rl start (train) or /rl brain start (use brain)");
    }

    private void tick() {
        if (brainRunning) {
            for (int i = 0; i < BRAIN_STEPS_PER_TICK; i++) {
                brainStep();
            }
        } else {
            trainer.tick();
        }
    }

    private void brainStep() {
        int a = brain.chooseAction(arena);
        int beforeX = arena.getX(), beforeZ = arena.getZ();
        if (a < 4) {
            int[][] dirs = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
            boolean ok = arena.move(dirs[a][0], dirs[a][1]);
            if (!ok) {
                getLogger().info("[DBG] move FAIL a=" + a + " at (x=" + arena.getX() + ",z=" + arena.getZ() + ") y=" + arena.getY());
            }
        } else if (a == 4) {
            arena.mine();
        } else {
            arena.craft();
        }
        appendTrace(episodeId(), brainSteps, a, beforeX, beforeZ, arena.getX(), arena.getZ(), arena.stateIndex(), arena.state());
        brainSteps++;
        if (brainSteps % 60 == 0) {
            getLogger().info("[RLBrain] step=" + brainSteps + " (x=" + arena.getX() + ",z=" + arena.getZ() + ") "
                    + brain.describe(arena));
        }
        if (arena.done()) {
            getLogger().info("[RLBrain] ✅ HOÀN THÀNH cuốc gỗ sau " + brainSteps + " bước! reset arena");
            brainSteps = 0;
            arena.reset();
        } else if (brainSteps >= 400) {
            getLogger().info("[RLBrain] ⏱ hết giờ (400 bước, chưa xong) — reset arena");
            brainSteps = 0;
            arena.reset();
        }
    }

    private int episodeId() {
        return (int) (System.currentTimeMillis() / 1000);
    }

    private void appendTrace(int ep, int step, int action, int bx, int bz, int ax, int az, int si, String stateStr) {
        try {
            java.nio.file.Files.write(
                    java.nio.file.Paths.get(getDataFolder().getAbsolutePath(), "trace.csv"),
                    (ep + "," + step + "," + action + "," + bx + "," + bz + "," + ax + "," + az + "," + si + "," + stateStr + "\n").getBytes(),
                    java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        } catch (Exception ignored) {
        }
    }

    @Override
    public boolean onCommand(CommandSender sender, Command cmd, String label, String[] args) {
        if (!cmd.getName().equalsIgnoreCase("rl")) return false;
        if (args.length == 0) return false;
        switch (args[0].toLowerCase()) {
            case "start":
                if (brain != null) { brainRunning = false; } // switch to training
                if (!trainer.isRunning()) trainer.start();
                else sender.sendMessage("Already running.");
                return true;
            case "stop":
                trainer.stop();
                brainRunning = false;
                return true;
            case "status":
                sender.sendMessage(String.format(
                        "RLSteve | train=%b ep=%d | brain_loaded=%d brain_run=%b",
                        trainer.isRunning(), trainer.episode(),
                        brain != null ? brain.stateCount() : 0, brainRunning));
                return true;
            case "reset":
                arena.reset();
                sender.sendMessage("Arena reset.");
                return true;
            case "brain":
                return onBrainCommand(sender, args);
            default:
                return false;
        }
    }

    private boolean onBrainCommand(CommandSender sender, String[] args) {
        if (args.length < 2) return false;
        switch (args[1].toLowerCase()) {
            case "start":
                if (brain == null) {
                    sender.sendMessage("Không có brain để load (thiếu qweights.txt).");
                    return true;
                }
                trainer.stop();
                brainRunning = true;
                brainSteps = 0;
                arena.reset();
                sender.sendMessage("Brain start! Bot đang tự chơi (greedy + mask). Xem log server.");
                return true;
            case "stop":
                brainRunning = false;
                sender.sendMessage("Brain stopped.");
                return true;
            case "status":
                sender.sendMessage("Brain: states=" + (brain != null ? brain.stateCount() : 0)
                        + " running=" + brainRunning
                        + (arena != null ? " | " + brain.describe(arena) : ""));
                return true;
            default:
                return false;
        }
    }
}