import { Alert, Linking } from "react-native";

import { searchUris } from "./spotify";

/** Opens the Spotify app when it is installed, otherwise the web player. */
export async function openInSpotify(title: string, artist: string): Promise<void> {
  for (const uri of searchUris(title, artist)) {
    try {
      if (await Linking.canOpenURL(uri)) {
        await Linking.openURL(uri);
        return;
      }
    } catch {
      // Fall through to the next candidate.
    }
  }
  try {
    await Linking.openURL(searchUris(title, artist)[1]);
  } catch {
    Alert.alert("Could not open Spotify", "Install Spotify or a web browser, then try again.");
  }
}
