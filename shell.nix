{ pkgs ? import <nixpkgs> {} }:

let
  runtimeLibs = with pkgs; [
    glib
    libGL
    libxkbcommon
    fontconfig
    freetype
    dbus
    libkrb5
    brotli
    libva
    libpulseaudio
    wayland
    libx11
    libxcb
    libxcb-cursor
    zstd
    zlib
    stdenv.cc.cc.lib
  ];
in
pkgs.mkShell {
  packages = runtimeLibs;
  shellHook = ''
    export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath runtimeLibs}''${NIX_LD_LIBRARY_PATH:+:$NIX_LD_LIBRARY_PATH}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  '';
}
