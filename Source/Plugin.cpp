#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "Meter.h"

static constexpr int kSlots = 4, kScope = 4096;

struct Reference {
    juce::File file;
    juce::AudioBuffer<float> original, play;   // play = resampled to the host rate
    double originalRate = 48000;
    float loudness = -120;                     // integrated LUFS of the whole file
};

struct Scope {                                 // audio thread -> spectrum display
    std::array<std::atomic<float>, kScope> data{};
    std::atomic<int> pos { 0 };
    void push(float v) { const int p = pos.load(); data[(size_t) p] = v; pos = (p + 1) % kScope; }
};

class RefDeck : public juce::AudioProcessor {
public:
    std::atomic<bool> listenRef { false }, levelMatch { true }, mono { false }, follow { false }, resetRequest { false };
    std::atomic<int> slot { 0 }, band { 0 };   // band: 0 full, 1 low, 2 mid, 3 high
    std::atomic<float> mixS { -120 }, mixI { -120 }, mixPeak { -120 }, mixCorr { 0 };
    std::atomic<float> refS { -120 }, refI { -120 }, refPeak { -120 }, refCorr { 0 };
    std::atomic<float> matchDb { 0 };
    Scope mixScope, refScope;
    double rate = 48000;

    RefDeck() : AudioProcessor(BusesProperties().withInput("In", juce::AudioChannelSet::stereo())
                                                .withOutput("Out", juce::AudioChannelSet::stereo())) {
        formats.registerBasicFormats();
    }

    bool load(int i, const juce::File& file) {
        std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(file));
        if (reader == nullptr || reader->lengthInSamples < 1
            || reader->lengthInSamples > (juce::int64) (reader->sampleRate * 900)) return false;   // 15 min limit
        auto ref = std::make_unique<Reference>();
        ref->file = file; ref->originalRate = reader->sampleRate;
        ref->original.setSize(2, (int) reader->lengthInSamples);
        reader->read(&ref->original, 0, (int) reader->lengthInSamples, 0, true, true);
        convert(*ref);
        { const juce::SpinLock::ScopedLockType l(lock); std::swap(refs[i], ref); if (slot == i) position = 0; }
        resetRequest = true;
        return true;
    }

    juce::String slotName(int i) const { return refs[i] ? refs[i]->file.getFileNameWithoutExtension() : "(empty)"; }

    void prepareToPlay(double sr, int) override {
        const juce::SpinLock::ScopedLockType l(lock);
        const bool changed = sr != rate;
        rate = sr;
        mixMeter.prepare(sr); refMeter.prepare(sr);
        for (int c = 0; c < 2; ++c) {
            low[c].setCoefficients(juce::IIRCoefficients::makeLowPass(sr, 200.0));
            midHi[c].setCoefficients(juce::IIRCoefficients::makeLowPass(sr, 2500.0));
            midLo[c].setCoefficients(juce::IIRCoefficients::makeHighPass(sr, 200.0));
            high[c].setCoefficients(juce::IIRCoefficients::makeHighPass(sr, 2500.0));
        }
        blend.reset(sr, 0.01);
        if (changed) for (auto& r : refs) if (r) convert(*r);
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& l) const override {
        return l.getMainInputChannelSet() == juce::AudioChannelSet::stereo()
            && l.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
    }

    void processBlock(juce::AudioBuffer<float>& buf, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals noDenormals;
        const juce::SpinLock::ScopedTryLockType l(lock);
        if (!l.isLocked()) return;                 // a file is loading: pass the mix through
        if (resetRequest.exchange(false)) { mixMeter.reset(); refMeter.reset(); }

        const Reference* ref = refs[slot.load()].get();
        const int length = ref ? ref->play.getNumSamples() : 0;
        bool running = true;
        if (follow && getPlayHead() != nullptr)
            if (auto info = getPlayHead()->getPosition()) {
                running = info->getIsPlaying();
                if (auto t = info->getTimeInSamples()) position = std::max<juce::int64>(0, (juce::int64) *t);
            }

        float gain = 1.0f;
        if (ref && levelMatch && mixMeter.integrated > -70 && ref->loudness > -70)
            gain = juce::Decibels::decibelsToGain(juce::jlimit(-24.0f, 24.0f, mixMeter.integrated - ref->loudness));
        matchDb = juce::Decibels::gainToDecibels(gain);
        blend.setTargetValue(listenRef && ref ? 1.0f : 0.0f);

        float* out[2] = { buf.getWritePointer(0), buf.getWritePointer(1) };
        for (int n = 0; n < buf.getNumSamples(); ++n) {
            const float mix[2] = { out[0][n], out[1][n] };
            float r[2] = { 0, 0 };
            if (length > 0 && running) {
                const int p = (int) (position++ % length);
                r[0] = ref->play.getSample(0, p); r[1] = ref->play.getSample(1, p);
                refMeter.push(r[0], r[1]);          // metered before level matching
                refScope.push(0.5f * (r[0] + r[1]) * gain);
            }
            mixMeter.push(mix[0], mix[1]);
            mixScope.push(0.5f * (mix[0] + mix[1]));

            const float b = blend.getNextValue();
            float o[2] = { mix[0] + b * (r[0] * gain - mix[0]), mix[1] + b * (r[1] * gain - mix[1]) };
            if (mono) o[0] = o[1] = 0.5f * (o[0] + o[1]);
            const int solo = band.load();
            for (int c = 0; c < 2; ++c) {
                const float lo = low[c].processSingleSampleRaw(o[c]);
                const float mid = midHi[c].processSingleSampleRaw(midLo[c].processSingleSampleRaw(o[c]));
                const float hi = high[c].processSingleSampleRaw(o[c]);
                out[c][n] = solo == 1 ? lo : solo == 2 ? mid : solo == 3 ? hi : o[c];
            }
        }
        mixS = mixMeter.shortTerm; mixI = mixMeter.integrated; mixPeak = mixMeter.peakDb; mixCorr = mixMeter.correlation;
        refS = refMeter.shortTerm; refI = ref ? ref->loudness : -120.0f; refPeak = refMeter.peakDb; refCorr = refMeter.correlation;
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Ref Deck"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& d) override {
        juce::ValueTree v("RefDeck");
        for (int i = 0; i < kSlots; ++i)
            if (refs[i]) v.setProperty("file" + juce::String(i), refs[i]->file.getFullPathName(), nullptr);
        v.setProperty("slot", slot.load(), nullptr);
        v.setProperty("match", levelMatch.load(), nullptr);
        v.setProperty("follow", follow.load(), nullptr);
        juce::MemoryOutputStream s(d, false); v.writeToStream(s);
    }
    void setStateInformation(const void* data, int size) override {
        auto v = juce::ValueTree::readFromData(data, (size_t) size);
        if (!v.hasType("RefDeck")) return;
        for (int i = 0; i < kSlots; ++i) {
            const juce::String path = v.getProperty("file" + juce::String(i)).toString();
            if (path.isNotEmpty() && juce::File(path).existsAsFile()) load(i, juce::File(path));
        }
        slot = juce::jlimit(0, kSlots - 1, (int) v.getProperty("slot", 0));
        levelMatch = (bool) v.getProperty("match", true);
        follow = (bool) v.getProperty("follow", false);
    }

private:
    void convert(Reference& r) const {
        const double ratio = r.originalRate / rate;
        const int in = r.original.getNumSamples(), out = juce::jmax(1, (int) (in / ratio));
        r.play.setSize(2, out);
        for (int c = 0; c < 2; ++c) {
            juce::LagrangeInterpolator interp;
            interp.process(ratio, r.original.getReadPointer(c), r.play.getWritePointer(c), out, in, 0);
        }
        refdeck::Meter m; m.prepare(rate);
        for (int i = 0; i < out; ++i) m.push(r.play.getSample(0, i), r.play.getSample(1, i));
        r.loudness = m.integrated;
    }

    juce::AudioFormatManager formats;
    juce::SpinLock lock;
    std::unique_ptr<Reference> refs[kSlots];
    juce::int64 position = 0;
    refdeck::Meter mixMeter, refMeter;
    juce::IIRFilter low[2], midLo[2], midHi[2], high[2];
    juce::SmoothedValue<float> blend;
};

class DeckEditor : public juce::AudioProcessorEditor, private juce::Timer {
    RefDeck& deck;
    juce::TextButton ab { "A  MIX" }, loadButton { "Load reference..." }, reset { "Reset meters" };
    juce::ToggleButton match { "Level match" }, monoButton { "Mono" }, follow { "Follow DAW" };
    juce::ComboBox slots, bands;
    std::unique_ptr<juce::FileChooser> chooser;
    juce::dsp::FFT fft { 12 };
    std::array<float, kScope * 2> work{};
    std::array<float, kScope / 2> mixSpec{}, refSpec{};

    void refreshSlots() {
        slots.clear(juce::dontSendNotification);
        for (int i = 0; i < kSlots; ++i) slots.addItem(juce::String(i + 1) + ". " + deck.slotName(i), i + 1);
        slots.setSelectedId(deck.slot + 1, juce::dontSendNotification);
    }
    void analyse(const Scope& scope, std::array<float, kScope / 2>& spec) {
        const int start = scope.pos.load();
        for (int i = 0; i < kScope; ++i) {
            const float w = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::twoPi * i / kScope);
            work[(size_t) i] = w * scope.data[(size_t) ((start + i) % kScope)].load();
        }
        std::fill(work.begin() + kScope, work.end(), 0.0f);
        fft.performFrequencyOnlyForwardTransform(work.data());
        for (size_t i = 0; i < spec.size(); ++i) {
            const float db = juce::Decibels::gainToDecibels(work[i] * 4.0f / kScope, -100.0f);
            spec[i] = juce::jmax(db, spec[i] - 2.0f);
        }
    }
    void drawSpectrum(juce::Graphics& g, juce::Rectangle<float> area, const std::array<float, kScope / 2>& spec, juce::Colour c) {
        juce::Path path;
        for (int x = 0; x <= (int) area.getWidth(); x += 2) {
            const double hz = 20.0 * std::pow(1000.0, x / (double) area.getWidth());
            const int bin = juce::jlimit(1, kScope / 2 - 1, (int) (hz * kScope / deck.rate));
            const float y = juce::jmap(juce::jlimit(-90.0f, 0.0f, spec[(size_t) bin]), -90.0f, 0.0f, area.getBottom(), area.getY());
            if (x == 0) path.startNewSubPath(area.getX(), y); else path.lineTo(area.getX() + (float) x, y);
        }
        g.setColour(c);
        g.strokePath(path, juce::PathStrokeType(1.6f));
    }
    void timerCallback() override {
        analyse(deck.mixScope, mixSpec); analyse(deck.refScope, refSpec);
        ab.setButtonText(deck.listenRef ? "B  REFERENCE" : "A  MIX");
        ab.setColour(juce::TextButton::buttonColourId, juce::Colour(deck.listenRef ? 0xffc2571a : 0xff1c6e8c));
        repaint();
    }
public:
    explicit DeckEditor(RefDeck& d) : AudioProcessorEditor(d), deck(d) {
        for (auto* c : std::initializer_list<juce::Component*> { &ab, &loadButton, &reset, &match, &monoButton, &follow, &slots, &bands })
            addAndMakeVisible(c);
        refreshSlots();
        bands.addItemList({ "Full range", "Low solo", "Mid solo", "High solo" }, 1);
        bands.setSelectedId(deck.band + 1, juce::dontSendNotification);
        match.setToggleState(deck.levelMatch, juce::dontSendNotification);
        monoButton.setToggleState(deck.mono, juce::dontSendNotification);
        follow.setToggleState(deck.follow, juce::dontSendNotification);
        ab.onClick = [this] { deck.listenRef = !deck.listenRef; };
        reset.onClick = [this] { deck.resetRequest = true; };
        match.onClick = [this] { deck.levelMatch = match.getToggleState(); };
        monoButton.onClick = [this] { deck.mono = monoButton.getToggleState(); };
        follow.onClick = [this] { deck.follow = follow.getToggleState(); };
        bands.onChange = [this] { deck.band = bands.getSelectedId() - 1; };
        slots.onChange = [this] { deck.slot = juce::jmax(0, slots.getSelectedId() - 1); deck.resetRequest = true; };
        const juce::Component::SafePointer<DeckEditor> safe(this);
        loadButton.onClick = [this, safe] {
            chooser = std::make_unique<juce::FileChooser>("Choose a reference track", juce::File(), "*.wav;*.aif;*.aiff;*.flac;*.mp3;*.ogg");
            chooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                [safe](const juce::FileChooser& fc) {
                    if (safe == nullptr || fc.getResult() == juce::File()) return;
                    if (!safe->deck.load(safe->deck.slot, fc.getResult()))
                        juce::AlertWindow::showMessageBoxAsync(juce::MessageBoxIconType::WarningIcon, "Ref Deck",
                            "Could not load that file (15 minutes maximum).");
                    safe->refreshSlots();
                });
        };
        setSize(720, 500);
        startTimerHz(30);
    }
    void paint(juce::Graphics& g) override {
        g.fillAll(juce::Colour(0xff15191d));
        const juce::Rectangle<float> graph(20, 108, 680, 230);
        g.setColour(juce::Colour(0xff222a31)); g.fillRect(graph);
        g.setColour(juce::Colours::grey);
        g.setFont(juce::FontOptions(12.0f));
        for (auto [hz, text] : { std::pair<double, const char*> { 100, "100" }, { 1000, "1k" }, { 10000, "10k" } }) {
            const float x = graph.getX() + graph.getWidth() * (float) (std::log(hz / 20) / std::log(1000.0));
            g.drawVerticalLine((int) x, graph.getY(), graph.getBottom());
            g.drawText(text, (int) x + 3, (int) graph.getBottom() - 16, 40, 14, juce::Justification::left);
        }
        drawSpectrum(g, graph, mixSpec, juce::Colour(0xff4cc3e8));
        drawSpectrum(g, graph, refSpec, juce::Colour(0xffff8a3d));

        auto value = [](float v) { return v <= -119 ? juce::String("--") : juce::String(v, 1); };
        const char* names[] = { "", "LUFS short", "LUFS integrated", "Peak dBFS", "Correlation" };
        const juce::String mix[] = { "MIX", value(deck.mixS), value(deck.mixI), value(deck.mixPeak), juce::String(deck.mixCorr.load(), 2) };
        const juce::String ref[] = { "REFERENCE", value(deck.refS), value(deck.refI), value(deck.refPeak), juce::String(deck.refCorr.load(), 2) };
        g.setFont(juce::FontOptions(16.0f));
        for (int i = 0; i < 5; ++i) {
            const int y = 350 + i * 24;
            g.setColour(juce::Colours::lightgrey); g.drawText(names[i], 20, y, 180, 22, juce::Justification::left);
            g.setColour(juce::Colour(0xff4cc3e8)); g.drawText(mix[i], 220, y, 140, 22, juce::Justification::right);
            g.setColour(juce::Colour(0xffff8a3d)); g.drawText(ref[i], 400, y, 140, 22, juce::Justification::right);
        }
        g.setColour(juce::Colours::lightgrey);
        g.drawText("Match " + juce::String(deck.matchDb.load(), 1) + " dB", 560, 350, 140, 22, juce::Justification::right);
    }
    void resized() override {
        ab.setBounds(20, 16, 170, 42);
        slots.setBounds(205, 22, 345, 30);
        loadButton.setBounds(560, 22, 140, 30);
        match.setBounds(20, 68, 120, 28);
        monoButton.setBounds(150, 68, 80, 28);
        follow.setBounds(240, 68, 120, 28);
        bands.setBounds(410, 68, 140, 28);
        reset.setBounds(560, 68, 140, 28);
    }
};

juce::AudioProcessorEditor* RefDeck::createEditor() { return new DeckEditor(*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new RefDeck(); }
