use mw_splat::utils::{init_env, rfd_ext::msg_error_fatal};

fn main() {
    init_env();

    if let Err(err) = mw_splat::app::run() {
        msg_error_fatal(err);
    }
}
