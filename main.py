                    model=LIVE_MODEL,
                    config=build_config(
                        state["handle"],
                        state["extras"],
                        realtime_config,
                        speech_config if state["speech"] else None,
                        transcribe=(device == "esp32"),
                        tools=tools,
                    ),
                ) as session:

                    logger.info(
                        f"Connected to Gemini Live API ({LIVE_MODEL})"
                        + (" (resumed)" if state["handle"] else "")
                    )

                    await run_session(
                        session,
                        out_q,
                        audio_q,
                        last_audio,
                        state,
                        client_gone,
                    )

            except Exception as e:
                state["last_error"] = str(e)
                logger.error(f"Gemini Live session error ({LIVE_MODEL}): {e}")

            if client_gone.is_set():
                break

            if time.time() - started > 20:
                quota_hits = 0
                quick_failures = 0

            err = state["last_error"].lower()

            is_quota = ("1011" in err) or ("quota" in err) or ("429" in err)

            if is_quota:

                quota_hits += 1

                if quota_hits > 6:
                    logger.error("Gemini का कोटा खत्म है, रुक रहे हैं।")
                    break

                wait = min(3 * quota_hits, 15)
                logger.warning(f"कोटा सीमा: {wait} सेकंड रुककर दोबारा जुड़ेंगे")
                await sleep_unless_gone(client_gone, wait)

                if client_gone.is_set():
                    break

            else:

                quota_hits = 0

                if time.time() - started < 4:

                    if state["extras"] or state["speech"]:
                        # जल्दी टूटा: एक्स्ट्रा सेटिंग (रिज़ंप्शन, भाषा) हटाकर कोशिश करो
                        logger.warning("रिज़ंप्शन और भाषा सेटिंग के बिना दोबारा कोशिश कर रहे हैं")
                        state["extras"] = False
                        state["speech"] = False
                        state["handle"] = None

                    else:
                        quick_failures += 1

                        if quick_failures >= 3:
                            logger.error("बार-बार कनेक्शन नहीं बन पाया, रुक रहे हैं")
                            break

                else:
                    quick_failures = 0

            # पुरानी आवाज़ साफ़ करो
            while not audio_q.empty():
                try:
                    audio_q.get_nowait()
                except asyncio.QueueEmpty:
                    break

            logger.info("Gemini से दोबारा जुड़ रहे हैं…")

            await asyncio.sleep(0.3)

    finally:

        reader.cancel()
        out_task.cancel()

        if device_key and active_devices.get(device_key) is client_gone:
            del active_devices[device_key]

        try:
            await asyncio.wait_for(websocket.close(), timeout=3)
        except Exception:
            pass

        logger.info("चैट बंद: इस चैट का सेंसर डेटा और याद मिट गई")
