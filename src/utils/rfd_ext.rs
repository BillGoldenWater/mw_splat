use core::fmt;

pub fn msg_error(msg: impl fmt::Debug) {
    rfd::MessageDialog::default()
        .set_title("Error")
        .set_level(rfd::MessageLevel::Error)
        .set_description(format!("{msg:?}"))
        .show();
}

pub fn msg_error_fatal(msg: impl fmt::Debug) {
    rfd::MessageDialog::default()
        .set_title("Fatal Error")
        .set_level(rfd::MessageLevel::Error)
        .set_description(format!("{msg:?}"))
        .show();
}
