package com.rlmaster;

import org.bukkit.command.Command;
import org.bukkit.command.CommandSender;
import org.bukkit.plugin.java.JavaPlugin;

import java.util.Arrays;

public class RlMasterPlugin extends JavaPlugin {
    private SkillLibrary library;
    private MasterRouter router;
    private String activeSkill = null;

    @Override
    public void onEnable() {
        library = new SkillLibrary();
        library.load(this);
        router = new MasterRouter(library);
        if (library.size() > 0) activeSkill = library.all().keySet().iterator().next();
        getLogger().info("RLMaster enabled. Skills=" + library.size()
                + " active=" + activeSkill + " — /rlmas list");
    }

    @Override
    public boolean onCommand(CommandSender sender, Command cmd, String label, String[] args) {
        if (!cmd.getName().equalsIgnoreCase("rlmas")) return false;
        if (args.length == 0) return false;
        switch (args[0].toLowerCase()) {
            case "list": {
                sender.sendMessage("§a[RLMaster] " + library.size() + " skill:");
                for (String id : library.all().keySet()) {
                    SkillNet n = library.get(id);
                    sender.sendMessage("  §e" + id + "§f (in=" + n.inDim + " act=" + n.outDim + ")");
                }
                return true;
            }
            case "status": {
                sender.sendMessage("§a[RLMaster] skills=" + library.size()
                        + " active=§e" + activeSkill);
                return true;
            }
            case "select": {
                if (args.length < 2) { sender.sendMessage("§c/rlmas select <id>"); return true; }
                String want = args[1];
                if (library.get(want) == null) { sender.sendMessage("§cKhông có skill: " + want); return true; }
                activeSkill = want;
                sender.sendMessage("§aActivated skill: §e" + want);
                return true;
            }
            case "auto": {
                if (args.length < 2) { sender.sendMessage("§c/rlmas auto <context> [obs...]"); return true; }
                String skillId = router.select(args[1]);
                if (skillId == null || library.get(skillId) == null) {
                    sender.sendMessage("§cRouter không tìm được skill cho: " + args[1]);
                    return true;
                }
                activeSkill = skillId;
                SkillNet net = library.get(skillId);
                sender.sendMessage("§a[Router] context '" + args[1] + "' -> §e" + skillId);
                if (args.length > 2) {
                    try {
                        double[] obs = parseObs(Arrays.copyOfRange(args, 2, args.length), net.inDim);
                        int a = net.predict(obs);
                        sender.sendMessage("  §7obs=" + Arrays.toString(obs)
                                + " -> action=§b" + a + "§7 logits=§b" + Arrays.toString(net.logits(obs)));
                    } catch (IllegalArgumentException e) {
                        sender.sendMessage("§c" + e.getMessage());
                    }
                }
                return true;
            }
            case "infer": {
                if (args.length < 3) { sender.sendMessage("§c/rlmas infer <id> <obs...>"); return true; }
                SkillNet net = library.get(args[1]);
                if (net == null) { sender.sendMessage("§cKhông có skill: " + args[1]); return true; }
                try {
                    double[] obs = parseObs(Arrays.copyOfRange(args, 2, args.length), net.inDim);
                    int a = net.predict(obs);
                    sender.sendMessage("§a" + args[1] + " -> action=§b" + a
                            + "§7 logits=" + Arrays.toString(net.logits(obs)));
                } catch (IllegalArgumentException e) {
                    sender.sendMessage("§c" + e.getMessage());
                }
                return true;
            }
            default:
                return false;
        }
    }

    private double[] parseObs(String[] parts, int dim) {
        double[] o = new double[parts.length];
        for (int i = 0; i < parts.length; i++) o[i] = Double.parseDouble(parts[i]);
        return o;
    }
}