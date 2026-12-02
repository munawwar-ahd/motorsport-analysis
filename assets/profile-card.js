(() => {
  'use strict';

  // Vanilla adaptation of React Bits <ProfileCard />
  const THEMES = {
    dark: {
      '--pc-frame': 'rgba(38, 35, 46, 0.66)',
      '--pc-frame-edge': 'rgba(255, 255, 255, 0.08)',
      '--pc-frame-highlight': 'rgba(255, 255, 255, 0.07)',
      '--pc-frame-shadow': '0 22px 44px -20px rgba(0, 0, 0, 0.8), 0 6px 16px -8px rgba(0, 0, 0, 0.5)',
      '--pc-tile': 'linear-gradient(180deg, #3a3644 0%, #27242f 100%)',
      '--pc-tile-edge': 'rgba(255, 255, 255, 0.07)',
      '--pc-tile-highlight': 'rgba(255, 255, 255, 0.12)',
      '--pc-tile-shadow': '0 4px 10px -4px rgba(0, 0, 0, 0.7)',
      '--pc-ink': '#f4f4f5',
      '--pc-muted': 'rgba(244, 244, 245, 0.72)',
      '--pc-hover': 'brightness(1.12)',
      '--pc-press': 'brightness(0.8)',
      '--pc-shade': 'rgba(0, 0, 0, 0.4)',
    },
    light: {
      '--pc-frame': 'rgba(240, 240, 243, 0.85)',
      '--pc-frame-edge': 'rgba(24, 24, 27, 0.08)',
      '--pc-frame-highlight': 'rgba(255, 255, 255, 0.95)',
      '--pc-frame-shadow': '0 22px 44px -22px rgba(24, 24, 27, 0.3), 0 6px 16px -10px rgba(24, 24, 27, 0.16)',
      '--pc-tile': 'linear-gradient(180deg, #ffffff 0%, #f6f6f8 100%)',
      '--pc-tile-edge': 'rgba(24, 24, 27, 0.08)',
      '--pc-tile-highlight': 'rgba(255, 255, 255, 1)',
      '--pc-tile-shadow': '0 4px 10px -5px rgba(24, 24, 27, 0.25)',
      '--pc-ink': '#27272a',
      '--pc-muted': 'rgba(39, 39, 42, 0.72)',
      '--pc-hover': 'brightness(0.97)',
      '--pc-press': 'brightness(0.92)',
      '--pc-shade': 'rgba(24, 24, 27, 0.14)',
    },
  };

  const FOILS = {
    dark: {
      '--pc-blend': 'color-dodge',
      '--pc-holo-filter': 'hue-rotate(0deg)',
      '--pc-sheen': 'rgba(255, 255, 255, 0.16)',
    },
    light: {
      '--pc-blend': 'multiply',
      '--pc-holo-filter': 'invert(1) hue-rotate(180deg)',
      '--pc-sheen': 'rgba(255, 255, 255, 0)',
    },
  };

  const GRAIN = `url("data:image/svg+xml,${encodeURIComponent(
    "<svg xmlns='http://www.w3.org/2000/svg' width='500' height='500'><filter id='g' x='0' y='0' width='100%' height='100%' color-interpolation-filters='sRGB'><feTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2' stitchTiles='stitch'/><feColorMatrix values='0.55 0 0 0 -0.24 0.55 0 0 0 -0.24 0.55 0 0 0 -0.24 0 0 0 0 1'/></filter><rect width='100%' height='100%' filter='url(#g)'/></svg>"
  )}")`;

  // Subtle tileable motorsport chevron-telemetry icon pattern for the holo mask
  const DEFAULT_ICON_PATTERN = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(
    `<svg xmlns="http://www.w3.org/2000/svg" width="84" height="84" viewBox="0 0 84 84">
      <g fill="none" stroke="rgba(255,255,255,0.45)" stroke-width="1.4" stroke-linecap="round">
        <path d="M12 24 L26 12 L40 24 M44 60 L58 48 L72 60"/>
        <path d="M12 60 L26 48 L40 60 M44 24 L58 12 L72 24" opacity="0.55"/>
        <circle cx="26" cy="36" r="2.2" fill="rgba(255,255,255,0.35)"/>
        <circle cx="58" cy="72" r="2.2" fill="rgba(255,255,255,0.35)"/>
      </g>
    </svg>`
  )}`;

  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

  const isDark = (color) => {
    const match = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(String(color || '').trim());
    if (!match) return null;
    const hex = match[1].length === 3 ? match[1].replace(/./g, (d) => d + d) : match[1];
    const [r, g, b] = [0, 2, 4].map((index) => parseInt(hex.slice(index, index + 2), 16) / 255);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5;
  };

  // Cache opaque alpha bounding-box metrics for cutout PNGs so busts sit flush behind the scrim
  const portraitCropCache = new Map();
  let scanCanvas = null;

  function computePortraitCrop(img, srcKey) {
    if (portraitCropCache.has(srcKey)) return portraitCropCache.get(srcKey);
    const w = img.naturalWidth;
    const h = img.naturalHeight;
    if (!w || !h) return { s: 1, xPct: 0, yPct: 0 };
    try {
      if (!scanCanvas) scanCanvas = document.createElement('canvas');
      scanCanvas.width = w;
      scanCanvas.height = h;
      const ctx = scanCanvas.getContext('2d', { willReadFrequently: true });
      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(img, 0, 0);
      const data = ctx.getImageData(0, 0, w, h).data;
      let minX = w, maxX = -1, minY = h, maxY = -1;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          if (data[(y * w + x) * 4 + 3] > 20) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      let result = { s: 1, xPct: 0, yPct: 0 };
      if (maxY >= minY && maxX >= minX) {
        const y1 = minY / h;
        const y2 = (maxY + 1) / h;
        const xc = (minX + maxX + 1) / (2 * w);
        const bottomPad = 1 - y2;
        if (bottomPad > 0.04) {
          const spanY = Math.max(0.25, y2 - y1);
          const s = clamp(0.88 / spanY, 1.05, 1.38);
          const aspectCover = Math.max(1, (w / h) / 0.8);
          const xPct = (0.5 - xc) * aspectCover * s * 100;
          const yPct = bottomPad * s * 100;
          result = { s, xPct, yPct };
        }
      }
      portraitCropCache.set(srcKey, result);
      return result;
    } catch (e) {
      return { s: 1, xPct: 0, yPct: 0 };
    }
  }

  function create(container, initialProps = {}) {
    const root = document.createElement('div');
    const body = document.createElement('div');
    body.className = 'profile-card__body';

    const tile = document.createElement('div');
    tile.className = 'profile-card__tile';

    const sheen = document.createElement('span');
    sheen.className = 'profile-card__sheen';

    const holo = document.createElement('span');
    holo.className = 'profile-card__holo';
    const holoGlow = document.createElement('span');
    holoGlow.className = 'profile-card__holo-glow';
    const holoShift = document.createElement('span');
    holoShift.className = 'profile-card__holo-shift';
    holo.appendChild(holoGlow);
    holo.appendChild(holoShift);

    const photo = document.createElement('img');
    photo.className = 'profile-card__photo';
    photo.loading = 'eager';
    photo.draggable = false;

    const fallback = document.createElement('div');
    fallback.className = 'profile-card__fallback';
    fallback.hidden = true;

    const scrim = document.createElement('span');
    scrim.className = 'profile-card__scrim';

    const info = document.createElement('div');
    info.className = 'profile-card__info';
    const nameEl = document.createElement('h3');
    nameEl.className = 'profile-card__name final-driver';
    const titleEl = document.createElement('p');
    titleEl.className = 'profile-card__title';
    info.appendChild(nameEl);
    info.appendChild(titleEl);

    const tileRim = document.createElement('span');
    tileRim.className = 'profile-card__tile-rim';

    tile.append(sheen, holo, photo, fallback, scrim, info, tileRim);

    const footer = document.createElement('div');
    footer.className = 'profile-card__footer';
    const avatarWrap = document.createElement('span');
    avatarWrap.className = 'profile-card__avatar';
    const avatarImg = document.createElement('img');
    avatarImg.alt = '';
    avatarImg.loading = 'eager';
    avatarImg.draggable = false;
    avatarWrap.appendChild(avatarImg);

    const metaWrap = document.createElement('div');
    metaWrap.className = 'profile-card__meta';
    const handleEl = document.createElement('span');
    handleEl.className = 'profile-card__handle';
    const statusEl = document.createElement('span');
    statusEl.className = 'profile-card__status';
    metaWrap.append(handleEl, statusEl);

    const contactBtn = document.createElement('button');
    contactBtn.type = 'button';
    contactBtn.className = 'profile-card__contact';
    const contactSvg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    contactSvg.setAttribute('viewBox', '0 0 24 24');
    contactSvg.setAttribute('width', '14');
    contactSvg.setAttribute('height', '14');
    contactSvg.setAttribute('fill', 'none');
    contactSvg.setAttribute('stroke', 'currentColor');
    contactSvg.setAttribute('stroke-width', '2');
    contactSvg.setAttribute('aria-hidden', 'true');
    const iconPath = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    iconPath.setAttribute('d', 'M5 12h14M13 6l6 6-6 6');
    contactSvg.appendChild(iconPath);
    const contactLbl = document.createElement('span');
    contactBtn.append(contactSvg, contactLbl);

    footer.append(avatarWrap, metaWrap, contactBtn);

    const glareEl = document.createElement('span');
    glareEl.className = 'profile-card__glare';
    const shadeEl = document.createElement('span');
    shadeEl.className = 'profile-card__shade';
    const rimEl = document.createElement('span');
    rimEl.className = 'profile-card__rim';

    body.append(tile, footer, glareEl, shadeEl, rimEl);
    root.appendChild(body);
    container.innerHTML = '';
    container.appendChild(root);

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const size = { width: root.offsetWidth || 280, height: root.offsetHeight || 350 };
    const x = { p: 0, v: 0, target: 0 };
    const y = { p: 0, v: 0, target: 0 };
    const light = { p: 0, target: 0 };
    let raf = 0;
    let last = 0;
    let slowUntil = 0;
    let touchId = null;
    let alive = true;
    let settings = { enableTilt: true, tiltStrength: 12, parallax: 8, intro: true };
    let currentContactHandler = null;
    let currentAvatarSrc = '';

    const write = () => {
      if (!alive) return;
      const angle = settings.enableTilt && !reduced ? settings.tiltStrength : 0;
      const tilt = Math.min(1, Math.hypot(x.p, y.p));
      const style = root.style;
      style.setProperty('--pc-light-x', `${((x.p + 1) * 0.5 * size.width).toFixed(1)}px`);
      style.setProperty('--pc-light-y', `${((y.p + 1) * 0.5 * size.height).toFixed(1)}px`);
      style.setProperty('--pc-pointer-x', `${((x.p + 1) * 50).toFixed(2)}%`);
      style.setProperty('--pc-pointer-y', `${((y.p + 1) * 50).toFixed(2)}%`);
      style.setProperty('--pc-band-x', `${(50 + x.p * 15).toFixed(2)}%`);
      style.setProperty('--pc-band-y', `${(50 + y.p * 15).toFixed(2)}%`);
      style.setProperty('--pc-rotate-x', `${(y.p * angle).toFixed(3)}deg`);
      style.setProperty('--pc-rotate-y', `${(-x.p * angle).toFixed(3)}deg`);
      style.setProperty('--pc-shift-x', `${(x.p * (reduced ? 0 : settings.parallax)).toFixed(2)}px`);
      style.setProperty('--pc-shift-y', `${(y.p * (reduced ? 0 : settings.parallax)).toFixed(2)}px`);
      style.setProperty('--pc-reach', tilt.toFixed(4));
      style.setProperty('--pc-tilt', (tilt * light.p).toFixed(4));
      style.setProperty('--pc-active', light.p.toFixed(4));
    };

    const frame = (now) => {
      if (!alive) return;
      const dt = Math.min(0.05, (now - last) / 1000 || 0);
      last = now;
      const slow = now < slowUntil;
      const stiffness = slow ? 24 : 120;
      const damping = slow ? 9 : 16;
      const steps = Math.max(1, Math.ceil(dt / (1 / 120)));
      const h = dt / steps;
      for (let i = 0; i < steps; i++) {
        for (const axis of [x, y]) {
          axis.v += (stiffness * (axis.target - axis.p) - damping * axis.v) * h;
          axis.p += axis.v * h;
        }
      }
      const tau = light.target > light.p ? 0.18 : slow ? 0.9 : 0.45;
      light.p += (light.target - light.p) * (1 - Math.exp(-dt / tau));
      write();
      const moving =
        Math.abs(x.target - x.p) > 0.0005 ||
        Math.abs(y.target - y.p) > 0.0005 ||
        Math.abs(x.v) > 0.0005 ||
        Math.abs(y.v) > 0.0005 ||
        Math.abs(light.target - light.p) > 0.002;
      if (moving) {
        raf = requestAnimationFrame(frame);
      } else {
        x.p = x.target;
        y.p = y.target;
        light.p = light.target;
        write();
        raf = 0;
      }
    };

    const wake = () => {
      if (raf || !alive) return;
      last = performance.now();
      raf = requestAnimationFrame(frame);
    };

    const aim = (nx, ny, on = true) => {
      x.target = clamp(nx, -1, 1);
      y.target = clamp(ny, -1, 1);
      light.target = on ? 1 : 0;
      slowUntil = 0;
      wake();
    };

    const aimAt = (event) => {
      const rect = root.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      aim(((event.clientX - rect.left) / rect.width) * 2 - 1, ((event.clientY - rect.top) / rect.height) * 2 - 1);
    };

    const release = () => aim(0, 0, false);

    const onEnter = (event) => { if (event.pointerType === 'mouse') aimAt(event); };
    const onMove = (event) => { if (event.pointerType === 'mouse' || event.pointerId === touchId) aimAt(event); };
    const onLeave = (event) => { if (event.pointerType === 'mouse') release(); };
    const onDown = (event) => {
      if (event.pointerType === 'mouse') return;
      touchId = event.pointerId;
      aimAt(event);
    };
    const onUp = (event) => {
      if (event.pointerId !== touchId) return;
      touchId = null;
      release();
    };

    root.addEventListener('pointerenter', onEnter);
    root.addEventListener('pointermove', onMove);
    root.addEventListener('pointerleave', onLeave);
    root.addEventListener('pointerdown', onDown);
    root.addEventListener('pointerup', onUp);
    root.addEventListener('pointercancel', onUp);

    contactBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (typeof currentContactHandler === 'function') currentContactHandler();
    });

    const observer = new ResizeObserver(() => {
      size.width = root.offsetWidth || 280;
      size.height = root.offsetHeight || 350;
      write();
    });
    observer.observe(root);

    function update(rawProps = {}) {
      const p = {
        avatarUrl: '',
        fallbackCode: '',
        iconUrl: DEFAULT_ICON_PATTERN,
        miniAvatarUrl: '',
        name: '',
        title: '',
        handle: '',
        status: '',
        statusColor: '#22c55e',
        contactText: 'Details',
        showUserInfo: true,
        onContactClick: null,
        theme: 'dark',
        backdropColor: '',
        radius: 14,
        holo: 0.8,
        glare: 0.5,
        enableTilt: true,
        tiltStrength: 12,
        parallax: 8,
        intro: true,
        width: 280,
        className: '',
        ...rawProps,
      };

      settings = {
        enableTilt: Boolean(p.enableTilt),
        tiltStrength: clamp(p.tiltStrength, 0, 30),
        parallax: Math.max(0, p.parallax),
        intro: Boolean(p.intro),
      };
      currentContactHandler = p.onContactClick;

      const palette = p.theme === 'light' ? 'light' : 'dark';
      const foil = p.backdropColor ? ((isDark(p.backdropColor) ?? palette === 'dark') ? 'dark' : 'light') : palette;
      const backdrop = p.backdropColor
        ? `linear-gradient(180deg, color-mix(in srgb, ${p.backdropColor}, #ffffff 12%) 0%, color-mix(in srgb, ${p.backdropColor}, #000000 24%) 100%)`
        : 'var(--pc-tile)';

      root.className = `profile-card ${p.className}`.trim();
      for (const [k, v] of Object.entries(THEMES[palette])) root.style.setProperty(k, v);
      for (const [k, v] of Object.entries(FOILS[foil])) root.style.setProperty(k, v);
      root.style.setProperty('--pc-card-w', typeof p.width === 'number' ? `${p.width}px` : p.width);
      root.style.setProperty('--pc-radius', `${Math.max(0, p.radius)}px`);
      root.style.setProperty('--pc-backdrop', backdrop);
      root.style.setProperty('--pc-holo', String(clamp(p.holo, 0, 1)));
      root.style.setProperty('--pc-glare', String(clamp(p.glare, 0, 1)));
      root.style.setProperty('--pc-parallax', `${Math.max(0, p.parallax)}px`);
      root.style.setProperty('--pc-status', p.statusColor);
      root.style.setProperty('--pc-grain', GRAIN);
      root.style.setProperty('--pc-pattern', p.iconUrl ? `url("${p.iconUrl}")` : 'linear-gradient(#000, #000)');
      root.style.setProperty('--pc-pattern-size', p.iconUrl ? '180% auto' : '100% 100%');
      root.style.setProperty('--pc-holo-gain', p.iconUrl ? '1.25' : '0.75');
      root.style.setProperty('--pc-holo-detail', p.iconUrl && foil === 'dark' ? '1' : '0');

      const syncPhotoCrop = () => {
        if (!photo.naturalWidth) return;
        const c = computePortraitCrop(photo, currentAvatarSrc);
        root.style.setProperty('--pc-crop-s', String(c.s.toFixed(4)));
        root.style.setProperty('--pc-crop-x', `${c.xPct.toFixed(2)}%`);
        root.style.setProperty('--pc-crop-y', `${c.yPct.toFixed(2)}%`);
      };

      fallback.textContent = p.fallbackCode || '';
      if (p.avatarUrl !== currentAvatarSrc) {
        currentAvatarSrc = p.avatarUrl || '';
        root.style.setProperty('--pc-crop-s', '1');
        root.style.setProperty('--pc-crop-x', '0%');
        root.style.setProperty('--pc-crop-y', '0%');
        if (currentAvatarSrc) {
          photo.hidden = false;
          fallback.hidden = true;
          photo.onerror = () => {
            photo.hidden = true;
            fallback.hidden = false;
          };
          photo.onload = () => {
            photo.hidden = false;
            fallback.hidden = true;
            syncPhotoCrop();
          };
          photo.src = currentAvatarSrc;
          photo.alt = p.name || '';
          if (photo.complete && photo.naturalWidth > 0) syncPhotoCrop();
        } else {
          photo.removeAttribute('src');
          photo.hidden = true;
          fallback.hidden = false;
        }
      } else {
        photo.alt = p.name || '';
        if (photo.complete && photo.naturalWidth > 0) syncPhotoCrop();
      }

      nameEl.textContent = p.name || '';
      nameEl.hidden = !p.name;
      titleEl.textContent = p.title || '';
      titleEl.hidden = !p.title;
      const hasInfo = Boolean(p.name || p.title);
      scrim.hidden = !hasInfo;
      info.hidden = !hasInfo;

      footer.hidden = !p.showUserInfo;
      if (p.showUserInfo) {
        if (p.miniAvatarUrl) {
          avatarWrap.hidden = false;
          if (avatarImg.getAttribute('src') !== p.miniAvatarUrl) avatarImg.src = p.miniAvatarUrl;
        } else {
          avatarWrap.hidden = true;
        }
        handleEl.textContent = p.handle ? `@${p.handle}` : '';
        handleEl.hidden = !p.handle;
        statusEl.textContent = p.status || '';
        statusEl.hidden = !p.status;
        if (p.contactText) {
          contactBtn.hidden = false;
          contactLbl.textContent = p.contactText;
          contactBtn.setAttribute('aria-label', p.name ? `${p.contactText} ${p.name}` : p.contactText);
        } else {
          contactBtn.hidden = true;
        }
      }

      size.width = root.offsetWidth || 280;
      size.height = root.offsetHeight || 350;
      write();
    }

    function destroy() {
      if (!alive) return;
      alive = false;
      cancelAnimationFrame(raf);
      observer.disconnect();
      root.removeEventListener('pointerenter', onEnter);
      root.removeEventListener('pointermove', onMove);
      root.removeEventListener('pointerleave', onLeave);
      root.removeEventListener('pointerdown', onDown);
      root.removeEventListener('pointerup', onUp);
      root.removeEventListener('pointercancel', onUp);
      if (root.parentNode) root.parentNode.removeChild(root);
    }

    update(initialProps);

    if (settings.intro && !reduced) {
      x.p = 0.62;
      y.p = -0.55;
      light.p = 1;
      slowUntil = performance.now() + 1400;
      write();
      wake();
    } else {
      write();
    }

    return {
      update,
      destroy,
      element: root,
    };
  }

  window.PitwallProfileCard = { create, DEFAULT_ICON_PATTERN };
})();
