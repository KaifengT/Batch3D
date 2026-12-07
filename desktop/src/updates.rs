use gpui_kit::component::WindowExt;
use gpui_kit::component::button::Button;
use gpui_kit::component::notification::{Notification, NotificationDelivery};
use gpui_kit::{AnyWindowHandle, App};
use semver::Version;
use serde::Deserialize;
use std::process::Command;

pub(crate) const VERSION: &str = env!("CARGO_PKG_VERSION");
pub(crate) const PROJECT_URL: &str = "https://github.com/KaifengT/Batch3D";
const RELEASES_URL: &str = "https://github.com/KaifengT/Batch3D/releases";
const LATEST_RELEASE_API: &str = "https://api.github.com/repos/KaifengT/Batch3D/releases/latest";

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    draft: bool,
    prerelease: bool,
}

impl Release {
    fn is_newer_than(&self, current: &Version) -> bool {
        if self.draft || self.prerelease {
            return false;
        }
        let tag = self.tag_name.trim();
        let version = Version::parse(tag.strip_prefix(['v', 'V']).unwrap_or(tag));
        version
            .is_ok_and(|version| version.pre.is_empty() && version.cmp_precedence(current).is_gt())
    }
}

fn latest_release() -> Option<Release> {
    // Use the system HTTPS client and certificate store on both desktop platforms.
    #[cfg(windows)]
    let mut curl = {
        use std::os::windows::process::CommandExt;
        use std::path::PathBuf;
        let system_root = PathBuf::from(std::env::var_os("SystemRoot")?);
        let mut curl = Command::new(system_root.join("System32").join("curl.exe"));
        curl.creation_flags(0x08000000);
        curl
    };
    #[cfg(not(windows))]
    let mut curl = Command::new("/usr/bin/curl");
    let reply = curl
        .args([
            "--disable",
            "--silent",
            "--fail",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "3",
            "--max-time",
            "6",
            "--max-filesize",
            "2097152",
            "--user-agent",
            "Batch3D Desktop",
            "--header",
            "Accept: application/vnd.github+json",
            LATEST_RELEASE_API,
        ])
        .output()
        .ok()?;
    if !reply.status.success() {
        return None;
    }
    serde_json::from_slice(&reply.stdout).ok()
}

struct UpdateAvailable;

pub(crate) fn check_on_startup(window: AnyWindowHandle, cx: &mut App) {
    let request = cx.background_executor().spawn(async {
        let current = Version::parse(VERSION).expect("Cargo package versions are valid SemVer");
        latest_release().is_some_and(|release| release.is_newer_than(&current))
    });
    cx.spawn(async move |cx| {
        if request.await {
            cx.update(|cx| {
                let _ = window.update(cx, |_, window, cx| {
                    window.push_notification(
                        Notification::info("A new Batch3D release is available.")
                            .id::<UpdateAvailable>()
                            .delivery(NotificationDelivery::InApp)
                            .action(|_, _, _| {
                                Button::new("open-batch3d-releases")
                                    .label("View release")
                                    .on_click(|_, _, cx| cx.open_url(RELEASES_URL))
                            }),
                        cx,
                    );
                });
            });
        }
    })
    .detach();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_newer_stable_release_tags_trigger_an_update() {
        let current = Version::new(2, 0, 0);
        let release = |tag: &str, draft, prerelease| Release {
            tag_name: tag.to_owned(),
            draft,
            prerelease,
        };
        for tag in ["v2.0.1", "2.10.0", "V3.0.0"] {
            assert!(release(tag, false, false).is_newer_than(&current), "{tag}");
        }
        for tag in ["v1.99.9", "2.0.0", "2.0.0+rebuild", "2.1.0-rc.2", "demo"] {
            assert!(!release(tag, false, false).is_newer_than(&current), "{tag}");
        }
        assert!(!release("2.1.0", true, false).is_newer_than(&current));
        assert!(!release("2.1.0", false, true).is_newer_than(&current));
    }
}
