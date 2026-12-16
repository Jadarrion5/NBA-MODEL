// Supabase project for the dashboard. The anon (publishable) key is meant to be public:
// with row-level security it reads nothing until the user signs in. Never put the
// service key here. Empty values show the built-in sample (web/demo-data.json).
// loginEmail: the one dashboard account (Supabase Auth). Set: the page asks only for the
// passphrase (that account's password). Empty: the page asks for email and password.
window.NBA_CONFIG = {
  loginEmail: "nba-dashboard@example.com",
  supabaseUrl: "https://qvbmzpibgrnkooyyoyst.supabase.co",
  supabaseAnonKey: "sb_publishable_-ZIAdDrsWacBKHbElRx0dQ_ljddnNhl"
};
