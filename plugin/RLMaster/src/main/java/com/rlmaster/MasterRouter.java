package com.rlmaster;

import java.util.HashMap;
import java.util.Map;

/**
 * Master Router (policy-bậc-cao v1, rule-based) — chọn skill theo ngữ cảnh.
 * Đây là "bộ não điều phối": nhìn context -> gọi skill con phù hợp.
 * (Bản sau có thể thay bằng PPO router đã train.)
 */
public class MasterRouter {
    private final SkillLibrary lib;

    public MasterRouter(SkillLibrary lib) {
        this.lib = lib;
    }

    public String select(String context) {
        switch (context.toLowerCase()) {
            case "explore": case "thám_hiểm": return "Exploration.json";
            case "navigate": case "định_hướng": return "Navigation.json";
            case "parkour": case "nhảy_khe": return "Parkour.json";
            case "aim": case "ngắm": return "Aim.json";
            case "pve": case "diệt_mob": return "PvE.json";
            case "swim": case "bơi": return "Swim.json";
            case "climb": case "leo": return "Climb.json";
            case "dodge_projectile": case "né_đạn": return "dodge_projectile.json";
            case "dodge_directional": case "né_hướng": return "dodge_directional_v2.json";
            case "dodge_terrain": case "né_địa_hình": return "dodge_terrain_v2.json";
            case "dodge_movement": case "né_timing": return "dodge_movement_v2.json";
            case "dodge_explosion": case "né_nổ": return "dodge_explosion.json";
            case "dodge_environment": case "né_môi_trường": return "dodge_environment.json";
            case "combat": case "chiến_đấu": return "dodge_directional_v2.json";
            default:
                // fallback: skill đầu tiên khả dụng
                return lib.size() > 0 ? lib.all().keySet().iterator().next() : null;
        }
    }
}