// SPDX-FileCopyrightText: 2026 Golden_Water
//
// SPDX-License-Identifier: MPL-2.0

use glam::UVec2;

pub trait UVec2Ext {
    fn div_ceil(self, rhs: u32) -> UVec2;
}

impl UVec2Ext for UVec2 {
    fn div_ceil(self, rhs: u32) -> UVec2 {
        self.map(|it| it.div_ceil(rhs))
    }
}
