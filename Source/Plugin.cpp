#include <JuceHeader.h>
#include "BinaryData.h"
using namespace juce;
using APVTS = AudioProcessorValueTreeState;

static const StringArray knobIds {"size","tone","width","lowcut","pulse","rlevel","gate","fade","pan","pitch","clevel","tamt","damt","ramt"};
static const StringArray knobNames {"Size","Tone","Width","Low cut","Pulse","Level","Gate","Fade","Pan","Pitch","Level","Stop time","Depth","Amount"};
static const StringArray boxIds {"rplace","length","prate","cplace","repeats","crate"};
static const StringArray boxNames {"Place","Length","Pulse rate","Place","Repeats","Rate"};
static const float lengths[] {1,2,4,8}, rates[] {1.f,.5f,.25f,.125f};   // beats

static APVTS::ParameterLayout layout() {
    APVTS::ParameterLayout l;
    const float def[] {.8f,.7f,1,.2f,0,.8f,.62f,.4f,0,.5f,.8f,.4f,.6f,.7f};
    for (int i = 0; i < knobIds.size(); ++i) l.add(std::make_unique<AudioParameterFloat>(ParameterID{knobIds[i],1}, knobNames[i], 0.f, 1.f, def[i]));
    const StringArray place {"Before","After"}, rate {"1/4","1/8","1/16","1/32"};
    const StringArray ch[] {place, {"1 beat","2 beats","1 bar","2 bars"}, rate, place, {"2","3","4","6","8","12","16"}, rate};
    const int bd[] {0,2,2,0,3,1};
    for (int i = 0; i < 6; ++i) l.add(std::make_unique<AudioParameterChoice>(ParameterID{boxIds[i],1}, boxNames[i], ch[i], bd[i]));
    for (auto id : {"reverb","chop","loop"}) l.add(std::make_unique<AudioParameterBool>(ParameterID{id,1}, id, String(id) != "loop"));
    for (auto id : {"tape","demon","radio"}) l.add(std::make_unique<AudioParameterBool>(ParameterID{id,1}, id, false));
    return l;
}

struct Proc : AudioProcessor {
    APVTS apvts {*this, nullptr, "S", layout()};
    AudioBuffer<float> cap, out;
    SpinLock lock;
    std::atomic<int> capPos {0}, playPos {-1};
    std::atomic<bool> recording {false};
    std::atomic<double> bpm {140.0};
    double sr = 44100;

    Proc() : AudioProcessor(BusesProperties().withInput("In", AudioChannelSet::stereo()).withOutput("Out", AudioChannelSet::stereo())) {}
    float v(const String& id) const { return apvts.getRawParameterValue(id)->load(); }
    void prepareToPlay(double s, int) override {
        const SpinLock::ScopedLockType sl(lock);
        if (s != sr || cap.getNumSamples() == 0) { sr = s; cap.setSize(2, int(s * 12)); capPos = 0; out.setSize(2, 0); playPos = -1; }
    }
    void releaseResources() override {}
    void processBlock(AudioBuffer<float>& b, MidiBuffer&) override {
        if (auto* h = getPlayHead()) if (auto p = h->getPosition()) if (auto t = p->getBpm()) bpm = *t;
        const int n = b.getNumSamples();
        if (recording) {
            int pos = capPos, m = jmin(n, cap.getNumSamples() - pos);
            for (int c = 0; c < 2; ++c) cap.copyFrom(c, pos, b, jmin(c, b.getNumChannels() - 1), 0, m);
            capPos = pos + m;
            if (m < n) recording = false;
        }
        const SpinLock::ScopedTryLockType sl(lock);
        int p = playPos;
        if (sl.isLocked() && p >= 0 && out.getNumSamples() > 0) {
            for (int i = 0; i < n; ++i) {
                if (p >= out.getNumSamples()) { if (v("loop") > .5f) p = 0; else { p = -1; break; } }
                for (int c = 0; c < b.getNumChannels(); ++c) b.addSample(c, i, out.getSample(jmin(c, 1), p));
                ++p;
            }
            playPos = p;
        }
    }

    // Builds the clip: [before FX][vocal][after FX]. Returns the vocal's offset in beats.
    float render() {
        const int total = capPos;
        if (recording || total < 64) return 0;
        int onset = 0;
        const float thr = .08f * cap.getMagnitude(0, total);
        while (onset < total - 64 && std::abs(cap.getSample(0, onset)) <= thr && std::abs(cap.getSample(1, onset)) <= thr) ++onset;
        onset = jmax(0, onset - int(sr * .005));
        const int len = total - onset;
        float* chans[] {cap.getWritePointer(0, onset), cap.getWritePointer(1, onset)};
        const AudioBuffer<float> voc(chans, 2, len);
        const double beat = sr * 60.0 / bpm;
        const bool rv = v("reverb") > .5f, ch = v("chop") > .5f;
        const bool rBefore = v("rplace") < .5f, cBefore = v("cplace") < .5f;
        const int reps = std::array<int,7>{2,3,4,6,8,12,16}[(size_t) v("repeats")] - 1;
        const int step = int(beat * rates[(int) v("crate")]);
        const int rLen = rv ? int(beat * lengths[(int) v("length")]) : 0, cLen = ch ? step * reps : 0;
        const int pre = jmax(rBefore ? rLen : 0, cBefore ? cLen : 0);
        const int post = jmax(rBefore ? 0 : rLen, cBefore ? 0 : cLen);
        AudioBuffer<float> r(2, pre + len + post); r.clear();
        for (int c = 0; c < 2; ++c) r.copyFrom(c, pre, voc, c, 0, len);

        if (rv) {
            // "Before": reverb the reversed vocal, then reverse it back to get a rising swell
            AudioBuffer<float> w(2, rLen); w.clear();
            AudioBuffer<float> src(2, len + rLen); src.clear();
            for (int c = 0; c < 2; ++c) { src.copyFrom(c, 0, voc, c, 0, len); if (rBefore) src.reverse(c, 0, len); }
            Reverb verb; verb.setSampleRate(sr);
            verb.setParameters({v("size"), 1.f - v("tone"), 1.f, 0.f, v("width"), 0.f});
            verb.processStereo(src.getWritePointer(0), src.getWritePointer(1), src.getNumSamples());
            const int from = rBefore ? jmin(int(beat * .25), len) : len;
            for (int c = 0; c < 2; ++c) {
                w.copyFrom(c, 0, src, c, from, rLen);
                IIRFilter hp; hp.setCoefficients(IIRCoefficients::makeHighPass(sr, 20.0 + v("lowcut") * 1000.0));
                hp.processSamples(w.getWritePointer(c), rLen);
                if (rBefore) w.reverse(c, 0, rLen);
                const double per = beat * rates[(int) v("prate")];
                for (int i = 0; i < rLen; ++i)
                    if (std::fmod((double) i, per) > per * .5) w.setSample(c, i, w.getSample(c, i) * (1.f - v("pulse")));
                r.addFrom(c, rBefore ? pre - rLen : pre + len, w, c, 0, rLen, v("rlevel") * 1.5f);
            }
        }
        if (ch) {
            const double ratio = std::pow(2.0, (v("pitch") - .5) * 2.0);      // +/- 1 octave
            const int on = jmax(1, int(step * jmax(.05f, v("gate")))), edge = int(sr * .003);
            const int sliceStart = cBefore ? 0 : jmax(0, len - step);
            for (int k = 0; k < reps; ++k) {
                const float t = float(k + 1) / float(reps);
                const float ramp = cBefore ? t : 1.f - float(k) / float(reps);
                const float g = v("clevel") * (1.f - v("fade") * (1.f - ramp));
                const float pan = v("pan") * (k % 2 ? 1.f : -1.f);
                const int at = cBefore ? pre - cLen + k * step : pre + len + k * step;
                for (int c = 0; c < 2; ++c) {
                    const float pg = g * jmin(1.f, c == 0 ? 1.f - pan : 1.f + pan);
                    for (int i = 0; i < on; ++i) {
                        const int s = sliceStart + int(i * ratio);
                        if (s >= len) break;
                        const float env = jmin(1.f, float(i) / edge, float(on - i) / edge);
                        r.addSample(c, at + i, voc.getSample(c, s) * pg * env);
                    }
                }
            }
        }
        const int N = r.getNumSamples();
        if (v("demon") > .5f) {                       // pitch down, same length (two crossfaded grains), plus grit
            const AudioBuffer<float> in(r);
            const double ratio = std::pow(2.0, -(3.0 + 9.0 * v("damt")) / 12.0), G = sr * .05;
            for (int c = 0; c < 2; ++c)
                for (int i = 0; i < N; ++i) {
                    double y = 0;
                    for (int k = 0; k < 2; ++k) {
                        const double ph = std::fmod(i + k * G * .5, G), at = i - ph + ph * ratio + G * (1 - ratio) * .5;
                        y += in.getSample(c, jlimit(0, N - 1, (int) at)) * std::pow(std::sin(MathConstants<double>::pi * ph / G), 2.0);
                    }
                    r.setSample(c, i, std::tanh(float(y) * 1.8f) * .7f);
                }
        }
        if (v("radio") > .5f) {                       // narrow band + distortion
            const float a = v("ramt");
            for (int c = 0; c < 2; ++c) {
                IIRFilter hp, lp;
                hp.setCoefficients(IIRCoefficients::makeHighPass(sr, 200.0 + 600.0 * a));
                lp.setCoefficients(IIRCoefficients::makeLowPass(sr, 5000.0 - 2500.0 * a));
                auto* d = r.getWritePointer(c);
                hp.processSamples(d, N); lp.processSamples(d, N);
                for (int i = 0; i < N; ++i) d[i] = std::tanh(d[i] * (1.f + 6.f * a)) * .6f;
            }
        }
        if (v("tape") > .5f) {                        // slows to a halt over the end of the clip
            const int T = jlimit(64, N, int(beat * (.5 + 3.5 * v("tamt"))));
            const AudioBuffer<float> in(r);
            for (int c = 0; c < 2; ++c)
                for (int i = 0; i < T; ++i) {
                    const double x = double(i) / T, read = N - T + T * (x - x * x * .5);
                    r.setSample(c, N - T + i, in.getSample(c, jmin(N - 1, (int) read)) * float(jmin(1.0, (1 - x) * 8)));
                }
        }
        const float peak = r.getMagnitude(0, r.getNumSamples());
        if (peak > .98f) r.applyGain(.98f / peak);
        const SpinLock::ScopedLockType sl(lock);
        out = std::move(r);
        return float(pre / beat);
    }
    bool writeWav(const File& f) {
        if (out.getNumSamples() == 0) return false;
        f.deleteFile();
        std::unique_ptr<FileOutputStream> os(f.createOutputStream());
        if (os == nullptr) return false;
        std::unique_ptr<AudioFormatWriter> w(WavAudioFormat().createWriterFor(os.get(), sr, 2, 24, {}, 0));
        if (w == nullptr) return false;
        os.release();
        return w->writeFromAudioSampleBuffer(out, 0, out.getNumSamples());
    }
    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "SukisFX 2"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const String getProgramName(int) override { return {}; }
    void changeProgramName(int, const String&) override {}
    void getStateInformation(MemoryBlock& d) override { if (auto x = apvts.copyState().createXml()) copyXmlToBinary(*x, d); }
    void setStateInformation(const void* d, int n) override { if (auto x = getXmlFromBinary(d, n)) apvts.replaceState(ValueTree::fromXml(*x)); }
};

static const Colour blood(0xff9b30ff), bone(0xffe8e0d5), night(0xff08060a);

struct Goth : LookAndFeel_V4 {
    Goth() {
        setColour(TextButton::buttonColourId, night); setColour(TextButton::textColourOffId, bone);
        setColour(ComboBox::backgroundColourId, night); setColour(ComboBox::outlineColourId, blood);
        setColour(ComboBox::textColourId, bone); setColour(Label::textColourId, bone);
        setColour(PopupMenu::backgroundColourId, night); setColour(PopupMenu::highlightedBackgroundColourId, blood);
        setColour(ToggleButton::textColourId, bone); setColour(ToggleButton::tickColourId, blood);
    }
    void drawRotarySlider(Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, Slider&) override {
        auto c = Rectangle<int>(x, y, w, h).toFloat().getCentre(); float rad = jmin(w, h) * .4f, a = a0 + pos * (a1 - a0);
        g.setColour(Colour(0xff17121a)); g.fillEllipse(c.x - rad, c.y - rad, rad * 2, rad * 2);
        Path p; p.addCentredArc(c.x, c.y, rad + 3, rad + 3, 0, a0, a, true);
        g.setColour(blood.withAlpha(.35f)); g.strokePath(p, PathStrokeType(6));
        g.setColour(Colour(0xffff4fd8)); g.strokePath(p, PathStrokeType(2));
        g.setColour(bone); g.drawLine({c, c.getPointOnCircumference(rad - 2, a)}, 2);
    }
};

struct Editor : AudioProcessorEditor, DragAndDropContainer, Timer {
    struct DragButton : TextButton {
        std::function<void()> onDrag;
        using TextButton::TextButton;
        void mouseDrag(const MouseEvent& e) override { if (e.getDistanceFromDragStart() > 6 && onDrag) { auto f = onDrag; f(); } }
    };
    Proc& p; Goth lf;
    Typeface::Ptr font = Typeface::createSystemTypefaceFor(BinaryData::goth_ttf, BinaryData::goth_ttfSize);
    Slider knob[14]; ComboBox box[6], presets;
    TextButton capture {"Capture"}, preview {"Preview"}, save {"Save WAV"};
    DragButton drag {"Drag clip to playlist"};
    ToggleButton reverb {"Reverb"}, chop {"Chop"}, loop {"Loop"}, tape {"Tape Stop"}, demon {"Demon"}, radio {"Radio"};
    OwnedArray<APVTS::SliderAttachment> sa; OwnedArray<APVTS::ComboBoxAttachment> ca; OwnedArray<APVTS::ButtonAttachment> ba;
    std::unique_ptr<FileChooser> chooser;
    String last; float offset = 0, phase = 0;

    Editor(Proc& pr) : AudioProcessorEditor(pr), p(pr) {
        setLookAndFeel(&lf);
        for (int i = 0; i < 14; ++i) {
            knob[i].setSliderStyle(Slider::RotaryHorizontalVerticalDrag); knob[i].setTextBoxStyle(Slider::NoTextBox, false, 0, 0);
            addAndMakeVisible(knob[i]); sa.add(new APVTS::SliderAttachment(p.apvts, knobIds[i], knob[i]));
        }
        for (int i = 0; i < 6; ++i) {
            box[i].addItemList(p.apvts.getParameter(boxIds[i])->getAllValueStrings(), 1);
            addAndMakeVisible(box[i]); ca.add(new APVTS::ComboBoxAttachment(p.apvts, boxIds[i], box[i]));
        }
        for (auto* b : std::initializer_list<Component*>{&capture,&preview,&drag,&save,&reverb,&chop,&loop,&presets,&tape,&demon,&radio}) addAndMakeVisible(b);
        ba.add(new APVTS::ButtonAttachment(p.apvts, "reverb", reverb));
        ba.add(new APVTS::ButtonAttachment(p.apvts, "chop", chop));
        ba.add(new APVTS::ButtonAttachment(p.apvts, "loop", loop));
        ba.add(new APVTS::ButtonAttachment(p.apvts, "tape", tape));
        ba.add(new APVTS::ButtonAttachment(p.apvts, "demon", demon));
        ba.add(new APVTS::ButtonAttachment(p.apvts, "radio", radio));
        presets.addItemList({"Blood Riser","Crypt Stutter","Cathedral","Nail Gun"}, 1);
        presets.setTextWhenNothingSelected("Presets");
        presets.onChange = [this] {
            // size, pulse, gate, pitch (0..1); length, repeats, rate, reverb, chop (index)
            static const float t[4][9] {{.85f,.6f,.8f,.5f,2,3,1,1,1},{.4f,0,.55f,.5f,0,4,2,0,1},{.98f,0,.85f,.5f,3,0,0,1,0},{.3f,.9f,.4f,.65f,1,6,3,1,1}};
            const char* ids[] {"size","pulse","gate","pitch","length","repeats","crate","reverb","chop"};
            const int i = presets.getSelectedItemIndex(); if (i < 0) return;
            for (int k = 0; k < 9; ++k) { auto* q = p.apvts.getParameter(ids[k]); q->setValueNotifyingHost(q->convertTo0to1(t[i][k])); }
        };
        capture.onClick = [this] {
            if (p.recording) p.recording = false;
            else { p.playPos = -1; p.capPos = 0; last = {}; p.recording = true; }
        };
        preview.onClick = [this] { p.playPos = p.playPos >= 0 ? -1 : 0; };
        drag.onDrag = [this] {
            auto dir = File::getSpecialLocation(File::userMusicDirectory).getChildFile("SukisFX2"); dir.createDirectory();
            auto f = dir.getNonexistentChildFile("suki", ".wav");
            if (p.writeWav(f)) performExternalDragDropOfFiles({f.getFullPathName()}, false, this);
        };
        save.onClick = [this] {
            chooser = std::make_unique<FileChooser>("Save WAV", File(), "*.wav");
            chooser->launchAsync(FileBrowserComponent::saveMode | FileBrowserComponent::warnAboutOverwriting,
                [this](const FileChooser& c) { if (c.getResult() != File()) p.writeWav(c.getResult().withFileExtension("wav")); });
        };
        setSize(820, 640); startTimerHz(30);
    }
    ~Editor() override { setLookAndFeel(nullptr); }

    void timerCallback() override {
        phase += .06f;
        String now = String(p.capPos.load()) + String(p.bpm.load());
        for (auto id : knobIds) now << p.v(id);
        for (auto id : boxIds) now << p.v(id);
        for (auto id : {"reverb","chop","tape","demon","radio"}) now << p.v(id);
        if (!p.recording && now != last && !isMouseButtonDown(true)) { last = now; offset = p.render(); }
        capture.setButtonText(p.recording ? "Stop capture" : "Capture");
        preview.setButtonText(p.playPos >= 0 ? "Stop preview" : "Preview");
        repaint();
    }
    void wave(Graphics& g, const AudioBuffer<float>& b, int n, Rectangle<int> a, Colour col) {
        g.setColour(col);
        for (int x = 0; x < a.getWidth() && n > a.getWidth(); ++x) {
            const int s = int((int64) x * n / a.getWidth());
            const float m = jmin(1.f, b.getMagnitude(0, s, n / a.getWidth())) * a.getHeight() * .5f;
            g.drawVerticalLine(a.getX() + x, a.getCentreY() - m, a.getCentreY() + m + 1);
        }
    }
    void text(Graphics& g, const String& s, float h, Rectangle<int> a, Justification j) {
        g.setFont(Font(FontOptions(font).withHeight(h))); g.drawText(s, a, j);
    }
    void paint(Graphics& g) override {
        g.setGradientFill(ColourGradient(Colour(0xff1a0730), 410, 0, night, 410, 640, false)); g.fillAll();
        const float glow = .5f + .5f * std::sin(phase);
        g.setColour(Colour(0xffff4fd8).withAlpha(.15f + .2f * glow));
        for (int dx = -3; dx <= 3; dx += 2) for (int dy = -3; dy <= 3; dy += 2) text(g, "SUKI", 64, {20 + dx, 4 + dy, 200, 66}, Justification::left);
        g.setColour(bone); text(g, "SUKI", 64, {20, 4, 200, 66}, Justification::left);
        text(g, "SukisFX 2", 22, {190, 32, 160, 28}, Justification::left);
        text(g, String(p.bpm.load(), 1) + " BPM", 20, {470, 24, 120, 28}, Justification::right);

        Rectangle<int> scope {20, 78, 780, 130};
        for (int k = 0; k < 14; ++k) {                       // moving "smoke" lines
            Path s;
            for (int x = 0; x <= 780; x += 12) {
                const float y = 143 + std::sin(x * .015f + phase * .7f + k * .35f) * (x / 780.f) * (k - 7) * 8;
                if (x == 0) s.startNewSubPath(20.f, y); else s.lineTo(20.f + x, y);
            }
            g.setColour(blood.withAlpha(.22f)); g.strokePath(s, PathStrokeType(1));
        }
        wave(g, p.out, p.out.getNumSamples(), scope, bone);
        wave(g, p.cap, p.capPos, {20, 214, 780, 36}, Colours::grey);
        if (p.playPos >= 0 && p.out.getNumSamples() > 0) {
            g.setColour(Colour(0xffff4fd8)); g.fillRect(20.f + 780.f * p.playPos / p.out.getNumSamples(), 78.f, 2.f, 130.f);
        }
        g.setColour(p.recording ? blood.withAlpha(glow) : blood); g.drawRect(scope, p.recording ? 4 : 1);
        g.setColour(bone);
        if (p.capPos == 0) text(g, "Press Capture, play your vocal, press Stop", 22, scope, Justification::centred);
        else text(g, "Place the clip " + String(offset, 2) + " beats before the vocal starts.", 17, {20, 288, 780, 22}, Justification::centred);
        for (int i = 0; i < 14; ++i) text(g, knobNames[i], 16, knob[i].getBounds().translated(0, 46).withHeight(20), Justification::centred);
        for (int i = 0; i < 6; ++i) text(g, boxNames[i], 16, box[i].getBounds().translated(0, -20).withHeight(18), Justification::left);
        g.setColour(blood); g.drawHorizontalLine(316, 20, 800); g.drawVerticalLine(425, 325, 525); g.drawHorizontalLine(535, 20, 800);
    }
    void resized() override {
        presets.setBounds(610, 24, 190, 28);
        capture.setBounds(20, 256, 150, 30); preview.setBounds(180, 256, 150, 30); drag.setBounds(340, 256, 230, 30);
        save.setBounds(580, 256, 120, 30); loop.setBounds(715, 256, 85, 30);
        reverb.setBounds(20, 324, 120, 26); chop.setBounds(445, 324, 120, 26);
        for (int i = 0; i < 6; ++i) box[i].setBounds((i < 3 ? 20 : 445) + (i % 3) * 122, 376, 110, 26);
        for (int i = 0; i < 11; ++i) knob[i].setBounds(i < 6 ? 20 + i * 66 : 445 + (i - 6) * 72, 430, 56, 48);
        ToggleButton* fx[] {&tape, &demon, &radio};
        for (int i = 0; i < 3; ++i) { fx[i]->setBounds(40 + i * 270, 562, 130, 26); knob[11 + i].setBounds(180 + i * 270, 548, 56, 48); }
    }
};
AudioProcessorEditor* Proc::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
