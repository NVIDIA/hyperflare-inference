// SPDX-License-Identifier: Apache-2.0
//! CLI driver for `flare swap`: multi-model catalogue validation, virtual-clock `swapsim`
//! evaluation, and turn-based VMM sleep/wake multi-core serving.

use crate::cli::SwapArgs;
use flare::swap::{
    SchedulerPolicy, SwapCatalogue, SwapServer,
    sim::{builtin_rtx5090_scenario, run_simulation},
};
use serde_json::json;
use std::{
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

pub fn run(
    args: SwapArgs,
    global_config: Option<&Path>,
    stop: &'static AtomicBool,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(scenario_arg) = args.simulate_builtin.as_deref() {
        return run_builtin_simulation(scenario_arg, args.json);
    }

    let Some(catalogue_path) = args.catalogue.as_deref() else {
        return Err(
            "`flare swap` requires a <CATALOGUE.toml> path (or `--simulate-builtin <SCENARIO>`)"
                .into(),
        );
    };

    let mut catalogue = SwapCatalogue::load(catalogue_path)?;
    if let Some(host) = args.host {
        catalogue.listen.host = host;
    }
    if let Some(port) = args.port {
        catalogue.listen.port = port;
    }
    if let Some(key_file) = args.api_key_file {
        catalogue.listen.api_key = None;
        catalogue.listen.api_key_file = Some(key_file);
    }

    if args.validate {
        let model_ids: Vec<&String> = catalogue.models.keys().collect();
        let group_names: Vec<&String> = catalogue.alias_groups.keys().collect();
        if args.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "valid": true,
                    "listen": format!("{}:{}", catalogue.listen.host, catalogue.listen.port),
                    "scheduler": match catalogue.scheduler.policy {
                        SchedulerPolicy::Turns => "turns",
                        SchedulerPolicy::Fifo => "fifo",
                    },
                    "pools": catalogue.pools,
                    "models": model_ids,
                    "alias_groups": group_names,
                }))?
            );
        } else {
            println!(
                "Valid swap catalogue ({} models, {} alias groups, scheduler={}).",
                catalogue.models.len(),
                catalogue.alias_groups.len(),
                match catalogue.scheduler.policy {
                    SchedulerPolicy::Turns => "turns",
                    SchedulerPolicy::Fifo => "fifo",
                }
            );
        }
        return Ok(());
    }

    let flare_bin = match args.flare_bin {
        Some(p) => p,
        None => std::env::current_exe().unwrap_or_else(|_| PathBuf::from("flare")),
    };

    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGINT, crate::stop as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, crate::stop as *const () as libc::sighandler_t);
    }

    SwapServer::serve_until_stopped(
        catalogue,
        flare_bin,
        global_config.map(Path::to_path_buf),
        stop,
    )?;
    Ok(())
}

fn run_builtin_simulation(
    scenario_arg: &str,
    json_out: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let names: Vec<&str> = if scenario_arg.eq_ignore_ascii_case("all") {
        vec!["busy", "alternate", "mixed", "flood", "broken"]
    } else {
        vec![scenario_arg]
    };

    let mut comparisons = Vec::with_capacity(names.len());
    for name in names {
        let fifo_spec = builtin_rtx5090_scenario(name, SchedulerPolicy::Fifo)?;
        let turns_spec = builtin_rtx5090_scenario(name, SchedulerPolicy::Turns)?;
        let fifo_rep = run_simulation(&fifo_spec)?;
        let turns_rep = run_simulation(&turns_spec)?;
        comparisons.push((name.to_owned(), fifo_rep, turns_rep));
    }

    if json_out {
        let rows: Vec<_> = comparisons
            .into_iter()
            .map(|(scenario, fifo, turns)| {
                json!({
                    "scenario": scenario,
                    "fifo": fifo,
                    "turns": turns,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows)?);
    } else {
        println!(
            "{:<12} {:<8} {:>8} {:>8} {:>10} {:>10}",
            "SCENARIO", "SCHED", "SCORE", "SWAPS", "SWAPS/HR", "LOST%"
        );
        for (scenario, fifo, turns) in comparisons {
            for rep in [fifo, turns] {
                println!(
                    "{:<12} {:<8} {:>8.3} {:>8} {:>10.1} {:>9.1}%",
                    scenario,
                    rep.scheduler,
                    rep.score,
                    rep.swaps,
                    rep.swaps_per_hour,
                    rep.lost_share * 100.0
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::cli::{Cli, Command};
    use clap::Parser;
    use std::net::{IpAddr, Ipv4Addr};
    use std::path::PathBuf;

    #[test]
    fn parses_flare_swap_subcommand_flags() {
        let parsed = Cli::try_parse_from([
            "flare",
            "swap",
            "/etc/flare/swap.toml",
            "--host",
            "0.0.0.0",
            "--port",
            "8088",
            "--validate",
            "--json",
        ])
        .unwrap();
        let Command::Swap(args) = parsed.command else {
            panic!("expected Swap command");
        };
        assert_eq!(args.catalogue, Some(PathBuf::from("/etc/flare/swap.toml")));
        assert_eq!(args.host, Some(IpAddr::V4(Ipv4Addr::UNSPECIFIED)));
        assert_eq!(args.port, Some(8088));
        assert!(args.validate);
        assert!(args.json);

        let sim = Cli::try_parse_from([
            "flare",
            "swap",
            "--simulate-builtin",
            "busy",
            "--json",
        ])
        .unwrap();
        let Command::Swap(sim_args) = sim.command else {
            panic!("expected Swap command");
        };
        assert_eq!(sim_args.simulate_builtin.as_deref(), Some("busy"));
        assert!(sim_args.json);
    }
}
