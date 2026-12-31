use sdl3::keyboard::Scancode;

macro_rules! keys {
    ($($key:ident => $scancode:ident),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Key {
            $($key,)*
            Other(i32),
        }

        impl Key {
            pub(crate) fn from_scancode(scancode: Scancode) -> Key {
                match scancode {
                    $(Scancode::$scancode => Key::$key,)*
                    other => Key::Other(other as i32),
                }
            }

            pub(crate) fn scancode(self) -> Option<Scancode> {
                match self {
                    $(Key::$key => Some(Scancode::$scancode),)*
                    Key::Other(raw) => Scancode::from_i32(raw),
                }
            }
        }
    };
}

keys! {
    A => A, B => B, C => C, D => D, E => E, F => F, G => G, H => H, I => I,
    J => J, K => K, L => L, M => M, N => N, O => O, P => P, Q => Q, R => R,
    S => S, T => T, U => U, V => V, W => W, X => X, Y => Y, Z => Z,
    Space => Space, Escape => Escape, Enter => Return, Tab => Tab,
    LCtrl => LCtrl, RCtrl => RCtrl,
    LShift => LShift, RShift => RShift,
    LAlt => LAlt, RAlt => RAlt,
}
